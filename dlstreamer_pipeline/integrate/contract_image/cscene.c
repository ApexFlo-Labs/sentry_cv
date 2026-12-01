
/* ---------------- scene windows: small-frame ring (scene_patch.py; user decision 2026-12-01) ----------------
   Appended to the COPY of her cgates.c by scene_patch.py. Per camera one shared memory block, written by a probe on
   the scene branch's sink (camera tee -> videorate <= SCENE_FPS -> vapostproc -> BGRx, height 224, camera aspect) and
   read by the camera's event process (scene_windows.py). No model runs here; only small frames are copied.
     header (1024 bytes, int64): [0] newest slot seq [1] frames written [2] frames too big [3] width [4] height
     NS slots x (64-byte slot header {seq, pts, t_real_ns, w, h} + SB bytes of packed BGRx rows)
   Writer: slot seq = 0, data, slot fields, slot seq = n (release), then header seq = n. Reader checks slot seq before
   and after copying (as the creader rings). */
typedef struct { unsigned char *base; long ns, sb, seq; gint W, H; } SceneRing;

static int scene_probe(void *pad, ProbeInfo *info, void *data) {
    SceneRing *r = data;
    void *buffer = info->data;
    volatile long long *h = (volatile long long *)r->base;
    if (r->W <= 0) {
        void *caps = gst_pad_get_current_caps(pad);
        if (!caps) return PROBE_OK;
        void *st = gst_caps_get_structure(caps, 0);
        gst_structure_get_int(st, "width", &r->W); gst_structure_get_int(st, "height", &r->H);
        gst_mini_object_unref(caps);
        h[3] = r->W; h[4] = r->H;
    }
    long row = (long)r->W * 4;
    if (r->W <= 0 || row * r->H > r->sb) { __atomic_add_fetch(&h[2], 1, __ATOMIC_RELAXED); return PROBE_OK; }
    long n = r->seq + 1;
    unsigned char *s = r->base + 1024 + (n % r->ns) * (64 + r->sb);
    volatile long long *sh = (volatile long long *)s;
    __atomic_store_n(&sh[0], 0, __ATOMIC_RELEASE);
    unsigned char *dst = s + 64;
    void *vm = gst_buffer_get_video_meta(buffer);
    unsigned char iv[256];
    gpointer p = 0; gint stride = 0;
    int ok = 0;
    if (vm && gst_video_meta_map(vm, 0, iv, &p, &stride, 1)) {
        for (int y = 0; y < r->H; y++) memcpy(dst + y * row, (unsigned char *)p + (long)y * stride, (size_t)row);
        gst_video_meta_unmap(vm, 0, iv); ok = 1;
    } else {
        extern int gst_buffer_map(void *buffer, void *info, int flags);
        extern void gst_buffer_unmap(void *buffer, void *info);
        struct { void *memory; int flags; unsigned char *data; unsigned long size, maxsize; void *user[4]; void *res[4]; } mi;
        if (gst_buffer_map(buffer, &mi, 1)) {
            if ((long)mi.size >= row * r->H) { memcpy(dst, mi.data, (size_t)(row * r->H)); ok = 1; }  /* BGRx default stride = width * 4 */
            gst_buffer_unmap(buffer, &mi);
        }
    }
    if (!ok) return PROBE_OK;
    r->seq = n;
    sh[1] = buf_pts(buffer); sh[2] = now_ns(CLOCK_REALTIME); sh[3] = r->W; sh[4] = r->H;
    __atomic_store_n(&sh[0], n, __ATOMIC_RELEASE);
    __atomic_store_n(&h[0], n, __ATOMIC_RELEASE);
    __atomic_add_fetch(&h[1], 1, __ATOMIC_RELAXED);
    return PROBE_OK;
}
void *cscene_new(void *base, long ns, long sb) {
    SceneRing *r = calloc(1, sizeof(SceneRing));
    r->base = base; r->ns = ns; r->sb = sb;
    return r;
}
void cscene_attach(void *r, void *pad) { gst_pad_add_probe(pad, PROBE_TYPE_BUFFER, scene_probe, r, 0); }
void cscene_reset(void *r) { ((SceneRing *)r)->W = 0; }  /* rebuilt camera source: read the frame size again */
