/* Run MNIST through the CPSNN gate LeNet-5 accelerator on a MicroZed 7020.
 *
 * Linux userspace on the PS, /dev/mem on the accelerator's AXI4-Lite window
 * (128 KB at 0x43c00000 by default).  Loads model.bin once (records of
 * {addr, n, words}), then runs images.bin (raw 784-byte MNIST images) and
 * compares the prediction and the ten OUT counts with golden.bin and the label
 * with labels.bin.  All four files come from `make board` (tools/pack_model.py).
 *
 * Batch mode (default): the images go into reserved DDR (--ddr, the kernel runs
 * with mem=768M) as 28 rows of 32 bytes, the accelerator fetches them and writes
 * the results back (32 bytes each); the host starts the batch, waits, and checks.
 * --host: the first version's path, pixels and results through the register window.
 *
 *   ./cpsnn_run_arm --dir /mnt/sdboot/cpsnn --n 10000 [--ctrl 0x43c00000] [--ddr 0x30000000] [--mhz 142.857]
 *
 * The register map is rtl/cpsnn_lenet_regs.vh. */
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
#define REG_RESULT_CNT  0x0020
#define REG_DMA_IMG     0x0048
#define REG_DMA_RES     0x004c
#define REG_DMA_START   0x0050
#define REG_DMA_DONE    0x0054
#define REG_DMA_STATUS  0x0058
#define REG_DMA_CYCLES  0x005c
#define REG_IMG         0x8000
#define CTRL_SPAN       0x20000
#define CAPABILITY_MAGIC 0x4c4e3504u                 /* LN5 v4: model.bin packed for LUTRAM gates, FC 24 neurons */
#define DDR_SPAN        0x01000000u          /* 16 MB: images at 0, results at RES_OFF */
#define IMG_STRIDE      896u
#define RES_OFF         0x00e00000u
#define RES_BYTES       32u

#define ST_IMG_FULL(s, half) (((s) >> (4 + (half))) & 1u)
#define ST_RESULTS(s)        (((s) >> 12) & 0x1fu)
#define ST_WSEL(s)           (((s) >> 20) & 1u)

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
    int verbose = 0, host = 0;
    double loop_s = 0;                 /* --loop S: after the checked batch, rerun it for S seconds (S < 0: forever) */
    for (int i = 1; i < argc; i++) {
        if      (!strcmp(argv[i], "--dir") && i + 1 < argc)  dir = argv[++i];
        else if (!strcmp(argv[i], "--ctrl") && i + 1 < argc) ctrl_base = strtoull(argv[++i], 0, 0);
        else if (!strcmp(argv[i], "--ddr") && i + 1 < argc)  ddr_base = strtoull(argv[++i], 0, 0);
        else if (!strcmp(argv[i], "--n") && i + 1 < argc)    n_images = atol(argv[++i]);
        else if (!strcmp(argv[i], "--mhz") && i + 1 < argc)  clock_mhz = atof(argv[++i]);
        else if (!strcmp(argv[i], "--host"))                 host = 1;
        else if (!strcmp(argv[i], "--verbose"))              verbose = 1;
        else if (!strcmp(argv[i], "--loop") && i + 1 < argc) loop_s = atof(argv[++i]);
        else { fprintf(stderr, "usage: %s --dir <bundle> [--n N] [--ctrl 0x43c00000] [--ddr 0x30000000] [--mhz F] [--host] [--verbose] [--loop S]\n", argv[0]); return 2; }
    }

    size_t model_len, img_len, lab_len, gold_len;
    uint8_t *model = slurp(dir, "model.bin", &model_len);
    uint8_t *imgs  = slurp(dir, "images.bin", &img_len);
    uint8_t *labs  = slurp(dir, "labels.bin", &lab_len);
    uint16_t *gold = slurp(dir, "golden.bin", &gold_len);
    if (!model || !imgs || !labs || !gold) return 1;
    long avail = (long)(img_len / 784);
    if (n_images < 0 || n_images > avail) n_images = avail;
    if (!host && n_images > 65535) n_images = 65535;

    int fd = open("/dev/mem", O_RDWR | O_SYNC);
    if (fd < 0) { perror("/dev/mem"); return 1; }
    ctrl = mmap(NULL, CTRL_SPAN, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t)ctrl_base);
    if (ctrl == MAP_FAILED) { perror("mmap ctrl"); return 1; }

    uint32_t cap = rd(REG_CAPABILITY);
    printf("capability 0x%08x (%s)\n", cap, cap == CAPABILITY_MAGIC ? "LN5 v4, batch DMA, LUTRAM gates, FC 24" : "UNEXPECTED");
    if (cap != CAPABILITY_MAGIC) return 1;
    uint32_t st = rd(REG_STATUS);
    if ((st & 0xf) || (rd(REG_DMA_STATUS) & 1)) { fprintf(stderr, "accelerator busy (status 0x%08x); reboot and reprogram\n", st); return 1; }
    while (ST_RESULTS(st)) { wr(REG_CONTROL, 1); st = rd(REG_STATUS); }   /* stale results */

    /* model: records of {addr u32, n u32, n words} */
    double t0 = now_ms();
    size_t off = 0, words = 0;
    while (off + 8 <= model_len) {
        uint32_t addr, n;
        memcpy(&addr, model + off, 4); memcpy(&n, model + off + 4, 4); off += 8;
        for (uint32_t i = 0; i < n; i++) { uint32_t w; memcpy(&w, model + off + 4 * i, 4); wr(addr + 4 * i, w); }
        off += 4 * (size_t)n; words += n;
    }
    printf("model: %zu words in %.1f ms\n", words, now_ms() - t0);
    wr(REG_CONTROL, 2);                                     /* clear the counters */

    long popped = 0, correct = 0, pred_bad = 0, count_bad = 0, rec_bad = 0;
    double ms;
    if (host) {
        long pushed = 0;
        t0 = now_ms();
        while (popped < n_images) {
            st = rd(REG_STATUS);
            if (pushed < n_images && !ST_IMG_FULL(st, ST_WSEL(st))) {
                const uint8_t *p = imgs + pushed * 784;
                for (int w = 0; w < 196; w++)
                    wr(REG_IMG + 4 * w, (uint32_t)p[4*w] | (uint32_t)p[4*w+1] << 8 | (uint32_t)p[4*w+2] << 16 | (uint32_t)p[4*w+3] << 24);
                wr(REG_IMG_COMMIT, 1);
                pushed++;
            }
            while (ST_RESULTS(st = rd(REG_STATUS))) {
                uint32_t pred = rd(REG_RESULT_PRED) & 0xf;
                const uint16_t *g = gold + popped * 11;
                int bad = 0;
                for (int j = 0; j < 10; j++)
                    if ((rd(REG_RESULT_CNT + 4 * j) & 0x3fff) != g[1 + j]) bad++;
                if (bad) count_bad++;
                if (pred != g[0]) pred_bad++;
                if (pred == labs[popped]) correct++;
                if (verbose || bad || pred != g[0])
                    printf("img %ld: pred %u golden %u label %u%s\n", popped, pred, g[0], labs[popped], bad ? "  COUNTS DIFFER" : "");
                wr(REG_CONTROL, 1);
                popped++;
            }
        }
        ms = now_ms() - t0;
        uint32_t cycles = rd(REG_CYCLES);
        printf("%ld images (register window): %.1f ms wall (%.0f img/s end to end)\n", popped, ms, popped * 1e3 / ms);
        printf("accelerator: %u busy cycles = %.1f us/img at %.3f MHz\n", cycles, cycles / (clock_mhz * popped), clock_mhz);
    } else {
        volatile uint32_t *ddr = mmap(NULL, DDR_SPAN, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t)ddr_base);
        if (ddr == MAP_FAILED) { perror("mmap ddr"); return 1; }
        if ((uint64_t)n_images * IMG_STRIDE > RES_OFF) { fprintf(stderr, "too many images for the DDR window\n"); return 1; }
        t0 = now_ms();
        /* 32-bit stores only: the mapping is uncached device memory */
        for (long i = 0; i < n_images; i++) {
            const uint8_t *p = imgs + i * 784;
            volatile uint32_t *d = ddr + i * (IMG_STRIDE / 4);
            for (int r = 0; r < 28; r++) {
                for (int w = 0; w < 7; w++) {
                    const uint8_t *q = p + r * 28 + 4 * w;
                    d[r * 8 + w] = (uint32_t)q[0] | (uint32_t)q[1] << 8 | (uint32_t)q[2] << 16 | (uint32_t)q[3] << 24;
                }
                d[r * 8 + 7] = 0;
            }
        }
        volatile uint32_t *res = ddr + RES_OFF / 4;
        for (long i = 0; i < n_images * (long)(RES_BYTES / 4); i++) res[i] = 0;
        printf("images: %ld x %u B into DDR at 0x%08llx in %.1f ms\n", n_images, IMG_STRIDE,
               (unsigned long long)ddr_base, now_ms() - t0);
        wr(REG_DMA_IMG, (uint32_t)ddr_base);
        wr(REG_DMA_RES, (uint32_t)(ddr_base + RES_OFF));
        t0 = now_ms();
        wr(REG_DMA_START, (uint32_t)n_images);
        uint32_t done = 0;
        while (done < (uint32_t)n_images) {
            done = rd(REG_DMA_DONE) & 0xffff;
            if (now_ms() - t0 > 60000.0) { fprintf(stderr, "timeout: %u of %ld results, DMA status 0x%x\n", done, n_images, rd(REG_DMA_STATUS)); break; }
        }
        ms = now_ms() - t0;
        uint32_t dst = rd(REG_DMA_STATUS), dcyc = rd(REG_DMA_CYCLES);
        for (long i = 0; i < (long)done; i++) {
            volatile uint32_t *r = res + i * (RES_BYTES / 4);
            uint16_t v[16];
            for (int k = 0; k < 8; k++) { uint32_t w = r[k]; v[2*k] = (uint16_t)w; v[2*k+1] = (uint16_t)(w >> 16); }
            const uint16_t *g = gold + i * 11;
            int bad = 0;
            for (int j = 0; j < 10; j++) if (v[1 + j] != g[1 + j]) bad++;
            if (v[15] != 0xa5a5 || ((uint32_t)v[12] | (uint32_t)v[13] << 16) != (uint32_t)i) rec_bad++;
            if (bad) count_bad++;
            if ((v[0] & 0xf) != g[0]) pred_bad++;
            if ((v[0] & 0xf) == labs[i]) correct++;
            if (verbose || bad || (v[0] & 0xf) != g[0])
                printf("img %ld: pred %u golden %u label %u%s\n", i, v[0], g[0], labs[i], bad ? "  COUNTS DIFFER" : "");
        }
        popped = done;
        printf("%ld images (batch DMA): %.1f ms wall (%.0f img/s end to end); DMA status 0x%x (rd err %u, wr err %u)\n",
               popped, ms, popped * 1e3 / ms, dst, (dst >> 1) & 1, (dst >> 2) & 1);
        printf("accelerator: %u batch cycles = %.2f us/img at %.3f MHz (%.0f img/s); %u result records malformed\n",
               dcyc, dcyc / (clock_mhz * popped), clock_mhz, clock_mhz * 1e6 * popped / dcyc, (unsigned)rec_bad);
        if (loop_s != 0) {
            /* power measurement: rerun the same batch back to back; every 100th batch the predictions are checked */
            double tl = now_ms(), tp = tl;
            long batches = 0, loop_bad = 0;
            fflush(stdout);
            while (loop_s < 0 || now_ms() - tl < loop_s * 1e3) {
                while (rd(REG_DMA_STATUS) & 1) ;
                wr(REG_DMA_START, (uint32_t)n_images);
                while ((rd(REG_DMA_DONE) & 0xffff) < (uint32_t)n_images) ;
                batches++;
                if (batches % 100 == 0)
                    for (long i = 0; i < n_images; i++)
                        if ((res[i * (RES_BYTES / 4)] & 0xf) != gold[i * 11]) loop_bad++;
                if (now_ms() - tp > 10000.0) {
                    tp = now_ms();
                    printf("loop: %.0f s, %ld batches of %ld, %.0f img/s, %ld checked predictions differing\n",
                           (tp - tl) / 1e3, batches, n_images, batches * n_images * 1e3 / (tp - tl), loop_bad);
                    fflush(stdout);
                }
            }
            printf("loop done: %ld batches, %ld checked predictions differing\n", batches, loop_bad);
            if (loop_bad) return 1;
        }
    }
    printf("accuracy %ld/%ld = %.2f%%   predictions differing from golden: %ld   count vectors differing: %ld\n",
           correct, popped, 100.0 * correct / popped, pred_bad, count_bad);
    return (pred_bad || count_bad || rec_bad || popped != n_images) ? 1 : 0;
}
