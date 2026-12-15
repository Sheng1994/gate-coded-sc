/* Run CIFAR-10 through the CPSNN gate VGG16 accelerator on a MicroZed 7020.
 *
 * Linux userspace on the PS: /dev/mem for the AXI4-Lite window (64 KB at
 * 0x43c00000) and for a reserved DDR range that holds the gate packet stream
 * (gates.bin, 7.95 MB; reserve it with mem=768M and pass --ddr 0x30000000).
 * Loads desc.bin (14 x 8 words), streams images.bin (raw 3x32x32 images) in
 * batches through the two input slots, pops results, compares with golden.bin
 * (per image: pred u32, 10 x u32 counts) and labels.bin.
 *
 *   ./cpsnn_vgg_run_arm --dir /mnt/sdboot/cpsnn_vgg --n 10000 [--ddr 0x30000000]
 * The register map is rtl/cpsnn_vgg_regs.vh. */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <time.h>

#define REG_CONTROL     0x0000
#define REG_STATUS      0x0004
#define REG_CYCLES      0x0008
#define REG_IMAGES      0x000c
#define REG_CAPABILITY  0x0010
#define REG_IMG_COMMIT  0x0014
#define REG_RESULT_PRED 0x0018
#define REG_N_LAYERS    0x001c
#define REG_RESULT_CNT  0x0020
#define REG_GATE_BASE   0x0048
#define REG_ENABLE      0x004c
#define REG_FETCH_BEATS 0x0050
#define REG_WAIT_CYCLES 0x0054
#define REG_AXI_ERROR   0x0058
#define REG_DESC        0x1000
#define REG_IMG         0x8000
#define CTRL_SPAN       0x10000
#define CAPABILITY_MAGIC 0x5647316u      /* "VG16" >> 4 */

#define ST_SLOT_FULL(s, slot) (((s) >> (2 + (slot))) & 1u)
#define ST_WSEL(s)            (((s) >> 4) & 1u)
#define ST_RESULTS(s)         (((s) >> 8) & 0x1fu)
#define ST_RUNNING(s)         (((s) >> 20) & 1u)

static volatile uint32_t *ctrl;
static void wr(uint32_t off, uint32_t v) { ctrl[off / 4] = v; }
static uint32_t rd(uint32_t off) { return ctrl[off / 4]; }

static void *slurp(const char *dir, const char *name, size_t *len)
{
    char path[512];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *p = malloc((size_t)n);
    if (!p || fread(p, 1, (size_t)n, f) != (size_t)n) { fprintf(stderr, "cannot read %s\n", path); free(p); fclose(f); return NULL; }
    fclose(f);
    *len = (size_t)n;
    return p;
}

static double now_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

int main(int argc, char **argv)
{
    const char *dir = ".";
    uint64_t ctrl_base = 0x43c00000, ddr_base = 0x30000000;
    long n_images = -1;
    double clock_mhz = 100.0;
    int verbose = 0;
    double loop_s = 0;                 /* --loop S: keep streaming the images (index mod N) for S seconds (S < 0: forever) */
    for (int i = 1; i < argc; i++) {
        if      (!strcmp(argv[i], "--dir") && i + 1 < argc)  dir = argv[++i];
        else if (!strcmp(argv[i], "--ctrl") && i + 1 < argc) ctrl_base = strtoull(argv[++i], 0, 0);
        else if (!strcmp(argv[i], "--ddr") && i + 1 < argc)  ddr_base = strtoull(argv[++i], 0, 0);
        else if (!strcmp(argv[i], "--n") && i + 1 < argc)    n_images = atol(argv[++i]);
        else if (!strcmp(argv[i], "--mhz") && i + 1 < argc)  clock_mhz = atof(argv[++i]);
        else if (!strcmp(argv[i], "--verbose"))              verbose = 1;
        else if (!strcmp(argv[i], "--loop") && i + 1 < argc) loop_s = atof(argv[++i]);
        else { fprintf(stderr, "usage: %s --dir <bundle> [--n N] [--ddr 0x30000000] [--ctrl 0x43c00000] [--loop S]\n", argv[0]); return 2; }
    }
    size_t gates_len, desc_len, img_len, lab_len, gold_len;
    uint8_t  *gates = slurp(dir, "gates.bin", &gates_len);
    uint32_t *desc  = slurp(dir, "desc.bin", &desc_len);
    uint8_t  *imgs  = slurp(dir, "images.bin", &img_len);
    uint8_t  *labs  = slurp(dir, "labels.bin", &lab_len);
    uint32_t *gold  = slurp(dir, "golden.bin", &gold_len);
    if (!gates || !desc || !imgs || !labs || !gold) return 1;
    long avail = (long)(img_len / 3072);
    if (n_images < 0 || n_images > avail) n_images = avail;
    unsigned n_layers = (unsigned)(desc_len / 32);

    int fd = open("/dev/mem", O_RDWR | O_SYNC);
    if (fd < 0) { perror("/dev/mem"); return 1; }
    ctrl = mmap(NULL, CTRL_SPAN, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t)ctrl_base);
    if (ctrl == MAP_FAILED) { perror("mmap ctrl"); return 1; }
    uint32_t cap = rd(REG_CAPABILITY);
    unsigned batch = cap & 0xf;
    printf("capability 0x%08x (%s, batch %u), %u layers\n", cap, (cap >> 4) == CAPABILITY_MAGIC ? "VG16" : "UNEXPECTED", batch, n_layers);
    if ((cap >> 4) != CAPABILITY_MAGIC) return 1;
    if (rd(REG_ENABLE) & 1) { fprintf(stderr, "accelerator already enabled: reboot and reprogram (the PL's DDR master only works on the first configuration after a boot)\n"); return 1; }

    /* gate packets into the reserved DDR */
    size_t span = (gates_len + 0xfff) & ~(size_t)0xfff;
    void *ddr = mmap(NULL, span, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t)ddr_base);
    if (ddr == MAP_FAILED) { perror("mmap ddr"); return 1; }
    double t0 = now_ms();
    memcpy(ddr, gates, gates_len);
    msync(ddr, span, MS_SYNC);
    printf("gate packets: %.2f MB at 0x%llx in %.0f ms\n", gates_len / 1e6, (unsigned long long)ddr_base, now_ms() - t0);
    for (unsigned i = 0; i < n_layers * 8; i++) wr(REG_DESC + 4 * i, desc[i]);
    wr(REG_N_LAYERS, n_layers);
    wr(REG_GATE_BASE, (uint32_t)ddr_base);
    wr(REG_CONTROL, 2);
    wr(REG_ENABLE, 1);

    long pushed = 0, popped = 0, correct = 0, pred_bad = 0, count_bad = 0;
    long n_run = n_images - n_images % batch;
    t0 = now_ms();
    double tp = t0;
    int looping = loop_s != 0;
    while (looping ? 1 : popped < n_run) {
        uint32_t st = rd(REG_STATUS);
        if (looping && loop_s > 0 && now_ms() - t0 > loop_s * 1e3) { looping = 0; n_run = pushed; }
        if (looping && now_ms() - tp > 10000.0) {
            tp = now_ms();
            printf("loop: %.0f s, %ld images, %.2f img/s, %ld predictions / %ld count vectors differing\n",
                   (tp - t0) / 1e3, popped, popped * 1e3 / (tp - t0), pred_bad, count_bad);
            fflush(stdout);
        }
        if ((looping || pushed < n_run) && !ST_SLOT_FULL(st, ST_WSEL(st))) {
            for (unsigned b = 0; b < batch; b++) {
                const uint8_t *p = imgs + ((pushed + b) % (n_images - n_images % batch)) * 3072;      /* 3 planes of 1024 */
                for (int q = 0; q < 1024; q++)
                    wr(REG_IMG + 4 * (b * 1024 + q), (uint32_t)p[q] | (uint32_t)p[1024 + q] << 8 | (uint32_t)p[2048 + q] << 16);
            }
            wr(REG_IMG_COMMIT, 1);
            pushed += batch;
        }
        while (ST_RESULTS(st = rd(REG_STATUS))) {
            uint32_t pred = rd(REG_RESULT_PRED) & 0xf;
            long k = popped % (n_images - n_images % batch);
            const uint32_t *g = gold + k * 11;
            int bad = 0;
            for (int j = 0; j < 10; j++) if (rd(REG_RESULT_CNT + 4 * j) != g[1 + j]) bad++;
            if (bad) count_bad++;
            if (pred != g[0]) pred_bad++;
            if (pred == labs[k]) correct++;
            if (verbose || bad || pred != g[0])
                printf("img %ld: pred %u golden %u label %u%s\n", popped, pred, g[0], labs[k], bad ? "  COUNTS DIFFER" : "");
            wr(REG_CONTROL, 1);
            popped++;
        }
    }
    double ms = now_ms() - t0;
    uint32_t cycles = rd(REG_CYCLES), done = rd(REG_IMAGES), beats = rd(REG_FETCH_BEATS), waitc = rd(REG_WAIT_CYCLES);
    printf("%ld images: %.1f ms wall (%.2f img/s end to end)\n", popped, ms, popped * 1e3 / ms);
    printf("accelerator: %u images, %u batch cycles = %.2f ms/img at %.0f MHz (%.2f img/s); waited %u cycles (%.1f%%) for packets; "
           "%u DDR beats = %.1f MB (%.0f MB/s); axi error %u\n", done, cycles, cycles / (clock_mhz * 1e3 * popped), clock_mhz,
           clock_mhz * 1e6 * popped / cycles, waitc, 100.0 * waitc / cycles, beats, beats * 8.0 / 1e6,
           beats * 8.0 / (cycles / (clock_mhz * 1e6)) / 1e6, rd(REG_AXI_ERROR));
    printf("accuracy %ld/%ld = %.2f%%   predictions differing from golden: %ld   count vectors differing: %ld\n",
           correct, popped, 100.0 * correct / popped, pred_bad, count_bad);
    return (pred_bad || count_bad) ? 1 : 0;
}
