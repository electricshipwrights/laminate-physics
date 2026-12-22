// Fast C99 3D Surface-Nets VOF Isosurface Extractor + 2x2 SSAA 3D Perspective Water Renderer
// Reads a padded 3D VOF grid (alpha, speed, wall_dist) of dimensions (NX, NY, NZ),
// extracts a watertight 3D manifold triangle mesh of the alpha = 0.50 water body,
// writes quantized binary mesh data for WebGL, and renders a 2x2-supersampled 3D PPM frame.

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    float x, y, z;
} Vec3;

static inline Vec3 v3(float x, float y, float z) { Vec3 r = {x, y, z}; return r; }
static inline Vec3 v3_add(Vec3 a, Vec3 b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline Vec3 v3_sub(Vec3 a, Vec3 b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline Vec3 v3_scale(Vec3 a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
static inline float v3_dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline Vec3 v3_cross(Vec3 a, Vec3 b) {
    return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
static inline Vec3 v3_norm(Vec3 a) {
    float l = sqrtf(v3_dot(a, a) + 1e-20f);
    return v3_scale(a, 1.0f / l);
}
static inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static int mul_size_overflow(size_t a, size_t b, size_t* out) {
    if (a != 0 && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static int parse_dim(const char* s, size_t* out, const char* name) {
    char* end = NULL;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < 2 || v > INT32_MAX) {
        fprintf(stderr, "surface_nets_3d: error: invalid grid dimension %s='%s' (must be integer >= 2)\n", name, s);
        return 0;
    }
    *out = (size_t)v;
    return 1;
}

static int parse_float_arg(const char* s, float* out, const char* name) {
    char* end = NULL;
    errno = 0;
    float v = strtof(s, &end);
    if (errno == ERANGE || end == s || *end != '\0' || !isfinite(v)) {
        fprintf(stderr, "surface_nets_3d: error: invalid float argument %s='%s'\n", name, s);
        return 0;
    }
    *out = v;
    return 1;
}

static void* checked_malloc(size_t count, size_t elem_size, const char* label) {
    size_t n = (count == 0) ? 1 : count;
    size_t bytes = 0;
    if (mul_size_overflow(n, elem_size, &bytes)) {
        fprintf(stderr, "surface_nets_3d: error: allocation size overflow for %s (%zu * %zu)\n", label, count, elem_size);
        return NULL;
    }
    void* p = malloc(bytes);
    if (!p) {
        fprintf(stderr, "surface_nets_3d: error: out of memory allocating %zu bytes for %s\n", bytes, label);
    }
    return p;
}

static void* checked_calloc(size_t count, size_t elem_size, const char* label) {
    size_t n = (count == 0) ? 1 : count;
    size_t bytes = 0;
    if (mul_size_overflow(n, elem_size, &bytes)) {
        fprintf(stderr, "surface_nets_3d: error: allocation size overflow for %s (%zu * %zu)\n", label, count, elem_size);
        return NULL;
    }
    void* p = calloc(n, elem_size);
    if (!p) {
        fprintf(stderr, "surface_nets_3d: error: out of memory zero-allocating %zu bytes for %s\n", bytes, label);
    }
    return p;
}

static int checked_fwrite(const void* ptr, size_t size, size_t nmemb, FILE* f, const char* path) {
    if (nmemb == 0) return 1;
    if (fwrite(ptr, size, nmemb, f) != nmemb) {
        fprintf(stderr, "surface_nets_3d: error: failed writing to '%s': %s\n", path, strerror(errno));
        return 0;
    }
    return 1;
}

typedef struct {
    uint32_t* quads;
    uint8_t*  q_plane;
    uint32_t* tris;
    uint8_t*  t_plane;
    size_t n_quads;
    size_t n_tris;
    size_t cap_quads;
} MeshBuffers;

static void mesh_buffers_free(MeshBuffers* mb) {
    free(mb->quads);
    free(mb->q_plane);
    free(mb->tris);
    free(mb->t_plane);
    mb->quads = NULL;
    mb->q_plane = NULL;
    mb->tris = NULL;
    mb->t_plane = NULL;
    mb->n_quads = 0;
    mb->n_tris = 0;
    mb->cap_quads = 0;
}

static int mesh_buffers_reserve(MeshBuffers* mb, size_t min_quads) {
    if (min_quads <= mb->cap_quads) return 1;
    size_t new_cap = (mb->cap_quads > 0) ? mb->cap_quads : 1024;
    while (new_cap < min_quads) {
        if (new_cap > SIZE_MAX / 2) {
            new_cap = min_quads;
            break;
        }
        new_cap *= 2;
    }

    size_t quads_bytes = 0, qplane_bytes = 0, tris_elems = 0, tris_bytes = 0, tplane_bytes = 0;
    if (mul_size_overflow(new_cap, 4 * sizeof(uint32_t), &quads_bytes) ||
        mul_size_overflow(new_cap, sizeof(uint8_t), &qplane_bytes) ||
        mul_size_overflow(new_cap, 2, &tplane_bytes) ||
        mul_size_overflow(tplane_bytes, 3, &tris_elems) ||
        mul_size_overflow(tris_elems, sizeof(uint32_t), &tris_bytes)) {
        fprintf(stderr, "surface_nets_3d: error: quad/tri buffer capacity overflow (%zu quads)\n", new_cap);
        return 0;
    }

    uint32_t* new_quads = (uint32_t*)realloc(mb->quads, quads_bytes);
    if (!new_quads) {
        fprintf(stderr, "surface_nets_3d: error: realloc failed for quads (%zu bytes)\n", quads_bytes);
        return 0;
    }
    mb->quads = new_quads;

    uint8_t* new_qplane = (uint8_t*)realloc(mb->q_plane, qplane_bytes);
    if (!new_qplane) {
        fprintf(stderr, "surface_nets_3d: error: realloc failed for q_plane (%zu bytes)\n", qplane_bytes);
        return 0;
    }
    mb->q_plane = new_qplane;

    uint32_t* new_tris = (uint32_t*)realloc(mb->tris, tris_bytes);
    if (!new_tris) {
        fprintf(stderr, "surface_nets_3d: error: realloc failed for tris (%zu bytes)\n", tris_bytes);
        return 0;
    }
    mb->tris = new_tris;

    uint8_t* new_tplane = (uint8_t*)realloc(mb->t_plane, tplane_bytes);
    if (!new_tplane) {
        fprintf(stderr, "surface_nets_3d: error: realloc failed for t_plane (%zu bytes)\n", tplane_bytes);
        return 0;
    }
    mb->t_plane = new_tplane;

    mb->cap_quads = new_cap;
    return 1;
}

static int emit_quad_pl(
    MeshBuffers* mb,
    int32_t v0, int32_t v1, int32_t v2, int32_t v3_id,
    int flip, uint8_t pl
) {
    if (v0 < 0 || v1 < 0 || v2 < 0 || v3_id < 0) return 1;
    if (mb->n_quads == SIZE_MAX || !mesh_buffers_reserve(mb, mb->n_quads + 1)) {
        return 0;
    }
    uint32_t u0 = (uint32_t)v0, u1 = (uint32_t)v1, u2 = (uint32_t)v2, u3 = (uint32_t)v3_id;
    size_t q = mb->n_quads;
    size_t t = mb->n_tris;
    if (!flip) {
        mb->quads[q * 4 + 0] = u0; mb->quads[q * 4 + 1] = u1;
        mb->quads[q * 4 + 2] = u2; mb->quads[q * 4 + 3] = u3;
        mb->q_plane[q] = pl;
        mb->tris[t * 3 + 0] = u0; mb->tris[t * 3 + 1] = u1; mb->tris[t * 3 + 2] = u2;
        mb->t_plane[t] = pl;
        mb->tris[(t + 1) * 3 + 0] = u0; mb->tris[(t + 1) * 3 + 1] = u2; mb->tris[(t + 1) * 3 + 2] = u3;
        mb->t_plane[t + 1] = pl;
    } else {
        mb->quads[q * 4 + 0] = u0; mb->quads[q * 4 + 1] = u3;
        mb->quads[q * 4 + 2] = u2; mb->quads[q * 4 + 3] = u1;
        mb->q_plane[q] = pl;
        mb->tris[t * 3 + 0] = u0; mb->tris[t * 3 + 1] = u2; mb->tris[t * 3 + 2] = u1;
        mb->t_plane[t] = pl;
        mb->tris[(t + 1) * 3 + 0] = u0; mb->tris[(t + 1) * 3 + 1] = u3; mb->tris[(t + 1) * 3 + 2] = u2;
        mb->t_plane[t + 1] = pl;
    }
    mb->n_quads = q + 1;
    mb->n_tris = t + 2;
    return 1;
}

// Camera projection (Width x Height supersampled buffer)
typedef struct {
    Vec3 eye, fwd, right, up;
    float fov_scale;
    int W, H;
} Camera;

static Camera make_camera(Vec3 eye, Vec3 target, float fov_deg, int W, int H) {
    Camera c;
    c.eye = eye;
    c.W = W;
    c.H = H;
    c.fwd = v3_norm(v3_sub(target, eye));
    Vec3 world_up = v3(0.0f, 0.0f, 1.0f);
    c.right = v3_norm(v3_cross(c.fwd, world_up));
    c.up = v3_cross(c.right, c.fwd);
    c.fov_scale = 1.0f / tanf(0.5f * fov_deg * 3.14159265f / 180.0f);
    return c;
}

static int project_pt(const Camera* cam, Vec3 p, float* sx, float* sy, float* depth) {
    Vec3 d = v3_sub(p, cam->eye);
    float cz = v3_dot(d, cam->fwd);
    if (cz <= 0.05f) return 0;
    float cx = v3_dot(d, cam->right);
    float cy = v3_dot(d, cam->up);
    float aspect = (float)cam->W / (float)cam->H;
    float ndc_x = (cx / cz) * (cam->fov_scale / aspect);
    float ndc_y = (cy / cz) * cam->fov_scale;
    *sx = (ndc_x * 0.5f + 0.5f) * (float)cam->W;
    *sy = (0.5f - ndc_y * 0.5f) * (float)cam->H;
    *depth = cz;
    return 1;
}

static void draw_line_3d(
    const Camera* cam, uint8_t* rgb, float* zbuf,
    Vec3 a, Vec3 b, uint8_t r, uint8_t g, uint8_t bl, float alpha_blend, int thickness
) {
    float x0, y0, z0, x1, y1, z1;
    if (!project_pt(cam, a, &x0, &y0, &z0)) return;
    if (!project_pt(cam, b, &x1, &y1, &z1)) return;
    float dx = x1 - x0, dy = y1 - y0;
    int steps = (int)(fmaxf(fabsf(dx), fabsf(dy)) * 1.25f) + 1;
    if (steps > 4000) steps = 4000;
    for (int s = 0; s <= steps; s++) {
        float t = (float)s / (float)steps;
        int px = (int)(x0 + dx * t + 0.5f);
        int py = (int)(y0 + dy * t + 0.5f);
        float pz = 1.0f / ((1.0f - t) / z0 + t / z1) - 0.004f;
        for (int oy = -thickness; oy <= thickness; oy++) {
            for (int ox = -thickness; ox <= thickness; ox++) {
                int qx = px + ox, qy = py + oy;
                if (qx < 0 || qx >= cam->W || qy < 0 || qy >= cam->H) continue;
                int idx = qy * cam->W + qx;
                if (pz <= zbuf[idx]) {
                    uint8_t* p = &rgb[idx * 3];
                    p[0] = (uint8_t)(p[0] * (1.0f - alpha_blend) + r * alpha_blend);
                    p[1] = (uint8_t)(p[1] * (1.0f - alpha_blend) + g * alpha_blend);
                    p[2] = (uint8_t)(p[2] * (1.0f - alpha_blend) + bl * alpha_blend);
                }
            }
        }
    }
}

static void raster_tri(
    const Camera* cam, uint8_t* rgb, float* zbuf,
    Vec3 p0, Vec3 p1, Vec3 p2,
    Vec3 c0, Vec3 c1, Vec3 c2,
    float opacity
) {
    float x0, y0, z0, x1, y1, z1, x2, y2, z2;
    if (!project_pt(cam, p0, &x0, &y0, &z0)) return;
    if (!project_pt(cam, p1, &x1, &y1, &z1)) return;
    if (!project_pt(cam, p2, &x2, &y2, &z2)) return;

    float area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
    if (fabsf(area) < 1e-4f) return;
    float inv_area = 1.0f / area;

    int minX = (int)floorf(fminf(x0, fminf(x1, x2)));
    int maxX = (int)ceilf(fmaxf(x0, fmaxf(x1, x2)));
    int minY = (int)floorf(fminf(y0, fminf(y1, y2)));
    int maxY = (int)ceilf(fmaxf(y0, fmaxf(y1, y2)));
    if (minX < 0) minX = 0;
    if (minY < 0) minY = 0;
    if (maxX >= cam->W) maxX = cam->W - 1;
    if (maxY >= cam->H) maxY = cam->H - 1;

    float iz0 = 1.0f / z0, iz1 = 1.0f / z1, iz2 = 1.0f / z2;
    for (int py = minY; py <= maxY; py++) {
        float fy = (float)py + 0.5f;
        for (int px = minX; px <= maxX; px++) {
            float fx = (float)px + 0.5f;
            float w0 = ((x1 - fx) * (y2 - fy) - (y1 - fy) * (x2 - fx)) * inv_area;
            float w1 = ((x2 - fx) * (y0 - fy) - (y2 - fy) * (x0 - fx)) * inv_area;
            float w2 = 1.0f - w0 - w1;
            if (w0 < -1e-4f || w1 < -1e-4f || w2 < -1e-4f) continue;

            float iz = w0 * iz0 + w1 * iz1 + w2 * iz2;
            float z = 1.0f / iz;
            int idx = py * cam->W + px;
            if (z < zbuf[idx]) {
                if (opacity >= 0.999f) {
                    zbuf[idx] = z;
                }
                float cr = (w0 * c0.x * iz0 + w1 * c1.x * iz1 + w2 * c2.x * iz2) * z;
                float cg = (w0 * c0.y * iz0 + w1 * c1.y * iz1 + w2 * c2.y * iz2) * z;
                float cb = (w0 * c0.z * iz0 + w1 * c1.z * iz1 + w2 * c2.z * iz2) * z;
                uint8_t r8 = (uint8_t)(clampf(cr, 0.0f, 1.0f) * 255.0f);
                uint8_t g8 = (uint8_t)(clampf(cg, 0.0f, 1.0f) * 255.0f);
                uint8_t b8 = (uint8_t)(clampf(cb, 0.0f, 1.0f) * 255.0f);
                uint8_t* dst = &rgb[idx * 3];
                if (opacity >= 0.999f) {
                    dst[0] = r8; dst[1] = g8; dst[2] = b8;
                } else {
                    dst[0] = (uint8_t)(dst[0] * (1.0f - opacity) + r8 * opacity);
                    dst[1] = (uint8_t)(dst[1] * (1.0f - opacity) + g8 * opacity);
                    dst[2] = (uint8_t)(dst[2] * (1.0f - opacity) + b8 * opacity);
                }
            }
        }
    }
}

static void draw_box_solid(
    const Camera* cam, uint8_t* rgb, float* zbuf,
    float x0, float x1, float y0, float y1, float z0, float z1,
    Vec3 base_col, Vec3 light_dir
) {
    Vec3 v[8] = {
        v3(x0, y0, z0), v3(x1, y0, z0), v3(x1, y1, z0), v3(x0, y1, z0),
        v3(x0, y0, z1), v3(x1, y0, z1), v3(x1, y1, z1), v3(x0, y1, z1)
    };
    const int faces[6][4] = {
        {0, 1, 5, 4}, // -Y front
        {1, 2, 6, 5}, // +X right
        {2, 3, 7, 6}, // +Y back
        {3, 0, 4, 7}, // -X left (slamming front face!)
        {4, 5, 6, 7}, // +Z roof
        {3, 2, 1, 0}  // -Z bottom
    };
    const Vec3 norms[6] = {
        v3(0, -1, 0), v3(1, 0, 0), v3(0, 1, 0), v3(-1, 0, 0), v3(0, 0, 1), v3(0, 0, -1)
    };
    for (int f = 0; f < 6; f++) {
        float ndl = fmaxf(0.0f, v3_dot(norms[f], light_dir));
        float shade = 0.36f + 0.64f * ndl;
        Vec3 c = v3_scale(base_col, shade);
        raster_tri(cam, rgb, zbuf, v[faces[f][0]], v[faces[f][1]], v[faces[f][2]], c, c, c, 1.0f);
        raster_tri(cam, rgb, zbuf, v[faces[f][0]], v[faces[f][2]], v[faces[f][3]], c, c, c, 1.0f);
    }
    const int edges[12][2] = {
        {0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4},{0,4},{1,5},{2,6},{3,7}
    };
    for (int e = 0; e < 12; e++) {
        draw_line_3d(cam, rgb, zbuf, v[edges[e][0]], v[edges[e][1]], 253, 224, 71, 0.85f, 1);
    }
}

static const uint8_t FONT5X7[50][7] = {
    // ' ' (0), '.' (1), ':' (2), '=' (3), '|' (4), '-' (5), '/' (6), '(' (7), ')' (8)
    {0,0,0,0,0,0,0}, {0,0,0,0,0,12,12}, {0,12,12,0,12,12,0}, {0,0,31,0,31,0,0},
    {4,4,4,4,4,4,4}, {0,0,0,31,0,0,0}, {1,2,2,4,8,8,16}, {2,4,8,8,8,4,2}, {8,4,2,2,2,4,8},
    // '0'..'9' (9..18)
    {14,17,19,21,25,17,14}, {4,12,4,4,4,4,14}, {14,17,1,6,8,16,31}, {31,2,4,6,1,17,14},
    {2,6,10,18,31,2,2}, {31,16,30,1,1,17,14}, {6,8,16,30,17,17,14}, {31,1,2,4,8,8,8},
    {14,17,17,14,17,17,14}, {14,17,17,15,1,2,12},
    // Full 'A'..'Z' (19..44)
    {14,17,17,31,17,17,17}, // A (19)
    {30,17,17,30,17,17,30}, // B (20)
    {14,17,16,16,16,17,14}, // C (21)
    {28,18,17,17,17,18,28}, // D (22)
    {31,16,16,30,16,16,31}, // E (23)
    {31,16,16,30,16,16,16}, // F (24)
    {14,17,16,23,17,17,15}, // G (25)
    {17,17,17,31,17,17,17}, // H (26)
    {14,4,4,4,4,4,14},      // I (27)
    {7,2,2,2,18,18,12},     // J (28)
    {17,18,20,24,20,18,17}, // K (29)
    {16,16,16,16,16,16,31}, // L (30)
    {17,27,21,21,17,17,17}, // M (31)
    {17,25,21,19,17,17,17}, // N (32)
    {14,17,17,17,17,17,14}, // O (33)
    {30,17,17,30,16,16,16}, // P (34)
    {14,17,17,17,21,18,13}, // Q (35)
    {30,17,17,30,20,18,17}, // R (36)
    {15,16,16,14,1,1,30},   // S (37)
    {31,4,4,4,4,4,4},       // T (38)
    {17,17,17,17,17,17,14}, // U (39)
    {17,17,17,17,17,10,4},  // V (40)
    {17,17,17,21,21,27,17}, // W (41)
    {17,17,10,4,10,17,17},  // X (42)
    {17,17,10,4,4,4,4},     // Y (43)
    {31,1,2,4,8,16,31},     // Z (44)
    // 'a'(45), 'k'(46), 'm'(47), 's'(48), 't'(49)
    {0,0,14,1,15,17,15}, {16,16,18,20,24,20,18}, {0,0,26,21,21,17,17}, {0,0,15,16,14,1,30}, {8,8,28,8,8,9,6}
};

static int glyph_idx(char ch) {
    if (ch == ' ') return 0;
    if (ch == '.') return 1;
    if (ch == ':') return 2;
    if (ch == '=') return 3;
    if (ch == '|') return 4;
    if (ch == '-') return 5;
    if (ch == '/') return 6;
    if (ch == '(') return 7;
    if (ch == ')') return 8;
    if (ch >= '0' && ch <= '9') return 9 + (ch - '0');
    if (ch >= 'A' && ch <= 'Z') return 19 + (ch - 'A');
    switch (ch) {
        case 'a': return 45; case 'k': return 46; case 'm': return 47; case 's': return 48; case 't': return 49;
    }
    return 0;
}

static void darken_rect(uint8_t* img, int W, int H, int x0, int y0, int rw, int rh, float keep) {
    for (int y = y0; y < y0 + rh; y++) {
        if (y < 0 || y >= H) continue;
        for (int x = x0; x < x0 + rw; x++) {
            if (x < 0 || x >= W) continue;
            int id = (y * W + x) * 3;
            img[id + 0] = (uint8_t)(img[id + 0] * keep + 6 * (1.0f - keep));
            img[id + 1] = (uint8_t)(img[id + 1] * keep + 10 * (1.0f - keep));
            img[id + 2] = (uint8_t)(img[id + 2] * keep + 20 * (1.0f - keep));
        }
    }
}

static void draw_hud_text(uint8_t* img, int W, int H, int x0, int y0, const char* txt, int scale, uint8_t r, uint8_t g, uint8_t b) {
    int cx = x0;
    for (int i = 0; txt[i] != '\0'; i++) {
        int gi = glyph_idx(txt[i]);
        for (int row = 0; row < 7; row++) {
            uint8_t bits = FONT5X7[gi][row];
            for (int col = 0; col < 5; col++) {
                if (bits & (1 << (4 - col))) {
                    for (int sy = 0; sy < scale; sy++) {
                        for (int sx = 0; sx < scale; sx++) {
                            int px = cx + col * scale + sx;
                            int py = y0 + row * scale + sy;
                            if (px >= 0 && px < W && py >= 0 && py < H) {
                                int id = (py * W + px) * 3;
                                img[id + 0] = r; img[id + 1] = g; img[id + 2] = b;
                            }
                        }
                    }
                }
            }
        }
        cx += 6 * scale;
    }
}

int main(int argc, char** argv) {
    if (argc < 12) {
        fprintf(stderr, "usage: surface_nets_3d in.bin nx ny nz x0 dx y0 dy z0 dz out_mesh.bin [out.ppm az_deg hud_str]\n");
        return 1;
    }
    const char* in_path = argv[1];
    size_t nx = 0, ny = 0, nz = 0;
    float x0 = 0.0f, dx = 0.0f, y0 = 0.0f, dy = 0.0f, z0 = 0.0f, dz = 0.0f;
    float az_deg = -56.0f;
    if (!parse_dim(argv[2], &nx, "nx") ||
        !parse_dim(argv[3], &ny, "ny") ||
        !parse_dim(argv[4], &nz, "nz") ||
        !parse_float_arg(argv[5], &x0, "x0") ||
        !parse_float_arg(argv[6], &dx, "dx") ||
        !parse_float_arg(argv[7], &y0, "y0") ||
        !parse_float_arg(argv[8], &dy, "dy") ||
        !parse_float_arg(argv[9], &z0, "z0") ||
        !parse_float_arg(argv[10], &dz, "dz")) {
        return 1;
    }
    const char* mesh_path = argv[11];
    const char* ppm_path = (argc > 12) ? argv[12] : "";
    if (argc > 13 && !parse_float_arg(argv[13], &az_deg, "az_deg")) {
        return 1;
    }
    const char* hud_str = (argc > 14) ? argv[14] : "";

    size_t n_xy = 0, n_tot = 0;
    size_t c_xy = 0, n_cubes = 0;
    if (mul_size_overflow(nx, ny, &n_xy) ||
        mul_size_overflow(n_xy, nz, &n_tot) ||
        mul_size_overflow(nx - 1, ny - 1, &c_xy) ||
        mul_size_overflow(c_xy, nz - 1, &n_cubes) ||
        n_cubes > (size_t)INT32_MAX) {
        fprintf(stderr, "surface_nets_3d: error: grid dimensions (%zu x %zu x %zu) overflow size limits\n", nx, ny, nz);
        return 1;
    }

    int rc = 0;
    float* alpha = NULL;
    float* speed = NULL;
    int32_t* cube_vid = NULL;
    Vec3* verts = NULL;
    float* v_spd = NULL;
    uint8_t* v_wall = NULL;
    MeshBuffers mb = {0};
    Vec3* smooth_acc = NULL;
    uint32_t* smooth_deg = NULL;
    Vec3* v_norm = NULL;
    uint8_t* rgb = NULL;
    float* zbuf = NULL;
    Vec3* v_col = NULL;
    Vec3* v_col_w = NULL;
    uint8_t* out_rgb = NULL;
    FILE* fi = NULL;
    FILE* fm = NULL;
    FILE* fp = NULL;
    int mesh_write_started = 0;
    int ppm_write_started = 0;

    alpha = (float*)checked_malloc(n_tot, sizeof(float), "alpha");
    speed = (float*)checked_malloc(n_tot, sizeof(float), "speed");
    if (!alpha || !speed) {
        rc = 3;
        goto cleanup;
    }

    fi = fopen(in_path, "rb");
    if (!fi) {
        fprintf(stderr, "surface_nets_3d: error: cannot open input '%s': %s\n", in_path, strerror(errno));
        rc = 2;
        goto cleanup;
    }
    size_t got_alpha = fread(alpha, sizeof(float), n_tot, fi);
    if (got_alpha != n_tot) {
        fprintf(stderr, "surface_nets_3d: error: truncated/failed read of alpha field from '%s' (got %zu/%zu floats)\n",
                in_path, got_alpha, n_tot);
        rc = 2;
        goto cleanup;
    }
    size_t got_speed = fread(speed, sizeof(float), n_tot, fi);
    if (got_speed != n_tot) {
        fprintf(stderr, "surface_nets_3d: error: truncated/failed read of speed field from '%s' (got %zu/%zu floats)\n",
                in_path, got_speed, n_tot);
        rc = 2;
        goto cleanup;
    }
    fclose(fi);
    fi = NULL;

    #define IDX(i, j, k) ((((size_t)(i) * ny) + (size_t)(j)) * nz + (size_t)(k))
    #define CIDX(i, j, k) ((((size_t)(i) * (ny - 1)) + (size_t)(j)) * (nz - 1) + (size_t)(k))

    cube_vid = (int32_t*)checked_malloc(n_cubes, sizeof(int32_t), "cube_vid");
    verts = (Vec3*)checked_malloc(n_cubes, sizeof(Vec3), "verts");
    v_spd = (float*)checked_malloc(n_cubes, sizeof(float), "v_spd");
    v_wall = (uint8_t*)checked_malloc(n_cubes, sizeof(uint8_t), "v_wall");
    if (!cube_vid || !verts || !v_spd || !v_wall) {
        rc = 3;
        goto cleanup;
    }
    for (size_t i = 0; i < n_cubes; i++) cube_vid[i] = -1;

    size_t n_verts = 0;
    const int edge_corners[12][2] = {
        {0,1},{2,3},{4,5},{6,7},
        {0,2},{1,3},{4,6},{5,7},
        {0,4},{1,5},{2,6},{3,7}
    };

    for (size_t i = 0; i < nx - 1; i++) {
        for (size_t j = 0; j < ny - 1; j++) {
            for (size_t k = 0; k < nz - 1; k++) {
                float a[8], s[8];
                Vec3 p[8];
                int mask = 0;
                for (int c = 0; c < 8; c++) {
                    size_t ci = i + (size_t)(c & 1);
                    size_t cj = j + (size_t)((c >> 1) & 1);
                    size_t ck = k + (size_t)((c >> 2) & 1);
                    size_t id = IDX(ci, cj, ck);
                    a[c] = alpha[id];
                    s[c] = speed[id];
                    p[c] = v3(x0 + (float)ci * dx, y0 + (float)cj * dy, z0 + (float)ck * dz);
                    if (a[c] >= 0.5f) mask |= (1 << c);
                }
                if (mask == 0 || mask == 255) continue;

                Vec3 acc = v3(0, 0, 0);
                float spd_acc = 0.0f;
                int cnt = 0;
                for (int e = 0; e < 12; e++) {
                    int c0 = edge_corners[e][0], c1 = edge_corners[e][1];
                    int b0 = (mask >> c0) & 1, b1 = (mask >> c1) & 1;
                    if (b0 == b1) continue;
                    float denom = a[c1] - a[c0];
                    float t = (fabsf(denom) > 1e-6f) ? (0.5f - a[c0]) / denom : 0.5f;
                    t = clampf(t, 0.0f, 1.0f);
                    acc = v3_add(acc, v3_add(v3_scale(p[c0], 1.0f - t), v3_scale(p[c1], t)));
                    spd_acc += (1.0f - t) * s[c0] + t * s[c1];
                    cnt++;
                }
                Vec3 pos = v3_scale(acc, 1.0f / (float)cnt);
                // Clamp strictly inside tank domain [0..3.22, -0.50..+0.50, 0..1.20]
                pos.x = clampf(pos.x, 0.0f, 3.22f);
                pos.y = clampf(pos.y, -0.505f, 0.505f);
                pos.z = clampf(pos.z, 0.0f, 1.22f);

                uint8_t bmask = 0;
                if (i == 0)      { bmask |= 1;  pos.x = 0.0f; }
                if (i == nx - 2) { bmask |= 2;  pos.x = 3.22f; }
                if (j == 0)      { bmask |= 4;  pos.y = -0.505f; }
                if (j == ny - 2) { bmask |= 8;  pos.y =  0.505f; }
                if (k == 0)      { bmask |= 16; pos.z = 0.0f; }

                size_t vid = n_verts++;
                cube_vid[CIDX(i, j, k)] = (int32_t)vid;
                verts[vid] = pos;
                v_spd[vid] = spd_acc / (float)cnt;
                v_wall[vid] = bmask;
            }
        }
    }

    if (!mesh_buffers_reserve(&mb, 1024)) {
        rc = 3;
        goto cleanup;
    }

    // X-edges: plane 1 = -X wall (i==0), plane 2 = +X wall (i==nx-2), plane 0 = interior free surface
    for (size_t i = 0; i < nx - 1; i++) {
        uint8_t pl = (i == 0) ? 1 : ((i == nx - 2) ? 2 : 0);
        for (size_t j = 1; j < ny - 1; j++) {
            for (size_t k = 1; k < nz - 1; k++) {
                int b0 = alpha[IDX(i, j, k)] >= 0.5f;
                int b1 = alpha[IDX(i + 1, j, k)] >= 0.5f;
                if (b0 == b1) continue;
                if (!emit_quad_pl(
                        &mb,
                        cube_vid[CIDX(i, j - 1, k - 1)],
                        cube_vid[CIDX(i, j,     k - 1)],
                        cube_vid[CIDX(i, j,     k    )],
                        cube_vid[CIDX(i, j - 1, k    )],
                        b0 ? 0 : 1, pl)) {
                    rc = 3;
                    goto cleanup;
                }
            }
        }
    }
    // Y-edges: plane 3 = -Y front glass (j==0), plane 4 = +Y back glass (j==ny-2), plane 0 = interior
    for (size_t i = 1; i < nx - 1; i++) {
        for (size_t j = 0; j < ny - 1; j++) {
            uint8_t pl = (j == 0) ? 3 : ((j == ny - 2) ? 4 : 0);
            for (size_t k = 1; k < nz - 1; k++) {
                int b0 = alpha[IDX(i, j, k)] >= 0.5f;
                int b1 = alpha[IDX(i, j + 1, k)] >= 0.5f;
                if (b0 == b1) continue;
                if (!emit_quad_pl(
                        &mb,
                        cube_vid[CIDX(i - 1, j, k - 1)],
                        cube_vid[CIDX(i - 1, j, k    )],
                        cube_vid[CIDX(i,     j, k    )],
                        cube_vid[CIDX(i,     j, k - 1)],
                        b0 ? 0 : 1, pl)) {
                    rc = 3;
                    goto cleanup;
                }
            }
        }
    }
    // Z-edges: plane 5 = -Z tank floor (k==0), plane 0 = interior free surface
    for (size_t i = 1; i < nx - 1; i++) {
        for (size_t j = 1; j < ny - 1; j++) {
            for (size_t k = 0; k < nz - 1; k++) {
                uint8_t pl = (k == 0) ? 5 : 0;
                int b0 = alpha[IDX(i, j, k)] >= 0.5f;
                int b1 = alpha[IDX(i, j, k + 1)] >= 0.5f;
                if (b0 == b1) continue;
                if (!emit_quad_pl(
                        &mb,
                        cube_vid[CIDX(i - 1, j - 1, k)],
                        cube_vid[CIDX(i,     j - 1, k)],
                        cube_vid[CIDX(i,     j,     k)],
                        cube_vid[CIDX(i - 1, j,     k)],
                        b0 ? 0 : 1, pl)) {
                    rc = 3;
                    goto cleanup;
                }
            }
        }
    }

    // Refuse to write corrupt uint16_t indices when vertex count exceeds 65,535.
    if (n_verts > (size_t)UINT16_MAX) {
        fprintf(stderr,
                "surface_nets_3d: error: extracted %zu vertices, exceeding uint16_t binary mesh index limit (%u); refusing to write corrupt indices\n",
                n_verts, (unsigned)UINT16_MAX);
        rc = 4;
        goto cleanup;
    }
    if (mb.n_quads > (size_t)UINT32_MAX) {
        fprintf(stderr,
                "surface_nets_3d: error: extracted %zu quads, exceeding uint32_t header limit (%u)\n",
                mb.n_quads, (unsigned)UINT32_MAX);
        rc = 4;
        goto cleanup;
    }

    // 3 passes of tangential Laplacian smoothing (free surface + smooth waterline sliding along locked glass planes!)
    smooth_acc = (Vec3*)checked_calloc(n_verts + 1, sizeof(Vec3), "smooth_acc");
    smooth_deg = (uint32_t*)checked_calloc(n_verts + 1, sizeof(uint32_t), "smooth_deg");
    v_norm = (Vec3*)checked_calloc(n_verts + 1, sizeof(Vec3), "v_norm");
    if (!smooth_acc || !smooth_deg || !v_norm) {
        rc = 3;
        goto cleanup;
    }

    if (n_verts > 0) {
        for (int pass = 0; pass < 3; pass++) {
            memset(smooth_acc, 0, n_verts * sizeof(Vec3));
            memset(smooth_deg, 0, n_verts * sizeof(uint32_t));
            for (size_t t = 0; t < mb.n_tris; t++) {
                uint32_t a = mb.tris[t * 3 + 0], b = mb.tris[t * 3 + 1], c = mb.tris[t * 3 + 2];
                smooth_acc[a] = v3_add(smooth_acc[a], v3_add(verts[b], verts[c])); smooth_deg[a] += 2;
                smooth_acc[b] = v3_add(smooth_acc[b], v3_add(verts[a], verts[c])); smooth_deg[b] += 2;
                smooth_acc[c] = v3_add(smooth_acc[c], v3_add(verts[a], verts[b])); smooth_deg[c] += 2;
            }
            for (size_t v = 0; v < n_verts; v++) {
                if (smooth_deg[v] > 0) {
                    Vec3 avg = v3_scale(smooth_acc[v], 1.0f / (float)smooth_deg[v]);
                    Vec3 p = v3_add(v3_scale(verts[v], 0.62f), v3_scale(avg, 0.38f));
                    uint8_t bm = v_wall[v];
                    if (bm & 1)  p.x = 0.0f;
                    if (bm & 2)  p.x = 3.22f;
                    if (bm & 4)  p.y = -0.505f;
                    if (bm & 8)  p.y =  0.505f;
                    if (bm & 16) p.z = 0.0f;
                    verts[v] = p;
                }
            }
        }

        // Compute smooth area-weighted vertex normals strictly from free-surface (plane==0) triangles
        // so vertical glass walls never bevel or darken the free-surface meniscus!
        for (size_t t = 0; t < mb.n_tris; t++) {
            if (mb.t_plane[t] != 0) continue;
            uint32_t a = mb.tris[t * 3 + 0], b = mb.tris[t * 3 + 1], c = mb.tris[t * 3 + 2];
            Vec3 fn = v3_cross(v3_sub(verts[b], verts[a]), v3_sub(verts[c], verts[a]));
            v_norm[a] = v3_add(v_norm[a], fn);
            v_norm[b] = v3_add(v_norm[b], fn);
            v_norm[c] = v3_add(v_norm[c], fn);
        }
        // Fallback for purely-wall vertices that touch zero plane==0 triangles
        for (size_t t = 0; t < mb.n_tris; t++) {
            if (mb.t_plane[t] == 0) continue;
            uint32_t a = mb.tris[t * 3 + 0], b = mb.tris[t * 3 + 1], c = mb.tris[t * 3 + 2];
            Vec3 fn = v3_cross(v3_sub(verts[b], verts[a]), v3_sub(verts[c], verts[a]));
            if (v3_dot(v_norm[a], v_norm[a]) < 1e-12f) v_norm[a] = v3_add(v_norm[a], fn);
            if (v3_dot(v_norm[b], v_norm[b]) < 1e-12f) v_norm[b] = v3_add(v_norm[b], fn);
            if (v3_dot(v_norm[c], v_norm[c]) < 1e-12f) v_norm[c] = v3_add(v_norm[c], fn);
        }
        for (size_t v = 0; v < n_verts; v++) {
            v_norm[v] = v3_norm(v_norm[v]);
        }
    }

    // Write compact full-resolution quantized binary quad mesh for WebGL:
    // Header: uint32 n_verts, uint32 n_quads
    // Per vertex: uint16 qx, qy, qz, uint8 qspd, uint8 bmask (8 bytes)
    // Per quad:   uint16 i0, i1, i2, i3 (8 bytes, winding: (i0,i1,i2) + (i0,i2,i3)) + uint8 plane (1 byte)
    fm = fopen(mesh_path, "wb");
    if (!fm) {
        fprintf(stderr, "surface_nets_3d: error: cannot open output mesh '%s': %s\n", mesh_path, strerror(errno));
        rc = 5;
        goto cleanup;
    }
    mesh_write_started = 1;
    {
        uint32_t hdr[2] = {(uint32_t)n_verts, (uint32_t)mb.n_quads};
        if (!checked_fwrite(hdr, sizeof(uint32_t), 2, fm, mesh_path)) {
            rc = 5;
            goto cleanup;
        }
        for (size_t v = 0; v < n_verts; v++) {
            uint16_t qx = (uint16_t)(clampf(verts[v].x / 3.22f, 0.0f, 1.0f) * 65535.0f + 0.5f);
            uint16_t qy = (uint16_t)(clampf((verts[v].y + 0.51f) / 1.02f, 0.0f, 1.0f) * 65535.0f + 0.5f);
            uint16_t qz = (uint16_t)(clampf(verts[v].z / 1.25f, 0.0f, 1.0f) * 65535.0f + 0.5f);
            uint8_t qs = (uint8_t)(clampf(v_spd[v] / 6.0f, 0.0f, 1.0f) * 255.0f + 0.5f);
            uint8_t fl = v_wall[v];
            if (!checked_fwrite(&qx, 2, 1, fm, mesh_path) ||
                !checked_fwrite(&qy, 2, 1, fm, mesh_path) ||
                !checked_fwrite(&qz, 2, 1, fm, mesh_path) ||
                !checked_fwrite(&qs, 1, 1, fm, mesh_path) ||
                !checked_fwrite(&fl, 1, 1, fm, mesh_path)) {
                rc = 5;
                goto cleanup;
            }
        }
        for (size_t q = 0; q < mb.n_quads * 4; q++) {
            uint32_t idx32 = mb.quads[q];
            if (idx32 > UINT16_MAX) {
                fprintf(stderr, "surface_nets_3d: error: quad index %u exceeds uint16_t limit\n", idx32);
                rc = 4;
                goto cleanup;
            }
            uint16_t idx16 = (uint16_t)idx32;
            if (!checked_fwrite(&idx16, 2, 1, fm, mesh_path)) {
                rc = 5;
                goto cleanup;
            }
        }
        if (!checked_fwrite(mb.q_plane, 1, mb.n_quads, fm, mesh_path)) {
            rc = 5;
            goto cleanup;
        }
        if (fclose(fm) != 0) {
            fm = NULL;
            fprintf(stderr, "surface_nets_3d: error: failed closing output mesh '%s': %s\n", mesh_path, strerror(errno));
            rc = 5;
            goto cleanup;
        }
        fm = NULL;
        mesh_write_started = 0;
    }

    // Optional high-resolution 2x2-SSAA 3D perspective PPM render!
    if (ppm_path[0] != '\0') {
        const int outW = 800, outH = 450;
        const int ssW = outW * 2, ssH = outH * 2;
        size_t ss_pix = (size_t)ssW * (size_t)ssH;
        rgb = (uint8_t*)checked_malloc(ss_pix, 3, "rgb");
        zbuf = (float*)checked_malloc(ss_pix, sizeof(float), "zbuf");
        v_col = (Vec3*)checked_malloc(n_verts + 1, sizeof(Vec3), "v_col");
        v_col_w = (Vec3*)checked_malloc(n_verts + 1, sizeof(Vec3), "v_col_w");
        out_rgb = (uint8_t*)checked_malloc((size_t)outW * (size_t)outH, 3, "out_rgb");
        if (!rgb || !zbuf || !v_col || !v_col_w || !out_rgb) {
            rc = 3;
            goto cleanup;
        }

        // Vertical dark slate -> deep navy studio gradient background
        for (int y = 0; y < ssH; y++) {
            float ty = (float)y / (float)(ssH - 1);
            uint8_t br = (uint8_t)(8 + ty * 10);
            uint8_t bg = (uint8_t)(14 + ty * 18);
            uint8_t bb = (uint8_t)(28 + ty * 28);
            for (int x = 0; x < ssW; x++) {
                int id = y * ssW + x;
                rgb[id * 3 + 0] = br;
                rgb[id * 3 + 1] = bg;
                rgb[id * 3 + 2] = bb;
                zbuf[id] = 1e9f;
            }
        }

        float az = az_deg * 3.14159265f / 180.0f;
        Vec3 target = v3(1.62f, 0.0f, 0.28f);
        float rad = 3.55f;
        Vec3 eye = v3(
            target.x + rad * cosf(az),
            target.y + rad * sinf(az),
            1.48f
        );
        Camera cam = make_camera(eye, target, 36.0f, ssW, ssH);
        Vec3 light_dir = v3_norm(v3(-0.42f, -0.56f, 0.72f));
        Vec3 fill_dir  = v3_norm(v3( 0.68f, -0.35f, 0.64f));

        // 1. Tank floor grid (z = 0)
        Vec3 fl0 = v3(0.0f, -0.505f, -0.002f), fl1 = v3(3.22f, -0.505f, -0.002f);
        Vec3 fl2 = v3(3.22f,  0.505f, -0.002f), fl3 = v3(0.0f,  0.505f, -0.002f);
        Vec3 flc = v3(0.085f, 0.125f, 0.195f);
        raster_tri(&cam, rgb, zbuf, fl0, fl1, fl2, flc, flc, flc, 1.0f);
        raster_tri(&cam, rgb, zbuf, fl0, fl2, fl3, flc, flc, flc, 1.0f);
        for (int gx = 0; gx <= 8; gx++) {
            float xm = gx * 0.4025f;
            draw_line_3d(&cam, rgb, zbuf, v3(xm, -0.505f, 0.0f), v3(xm, 0.505f, 0.0f), 64, 82, 108, 0.55f, 0);
        }
        for (int gy = -2; gy <= 2; gy++) {
            float ym = gy * 0.25f;
            draw_line_3d(&cam, rgb, zbuf, v3(0.0f, ym, 0.0f), v3(3.22f, ym, 0.0f), 64, 82, 108, 0.55f, 0);
        }

        // 2. Solid MARIN instrumented rectangular obstacle box [2.3955..2.5565] x [-0.2015..0.2015] x [0..0.161]
        draw_box_solid(&cam, rgb, zbuf, 2.3955f, 2.5565f, -0.2015f, 0.2015f, 0.0f, 0.161f, v3(0.92f, 0.58f, 0.15f), light_dir);

        // 3. Shade all 3D water vertices (free-surface color in v_col, wall-contact color in v_col_w)
        for (size_t v = 0; v < n_verts; v++) {
            Vec3 N = v_norm[v];
            Vec3 V = v3_norm(v3_sub(cam.eye, verts[v]));
            float ndv = fabsf(v3_dot(N, V));
            float fresnel = powf(1.0f - clampf(ndv, 0.0f, 1.0f), 2.6f);
            float ndl1 = fmaxf(0.0f, v3_dot(N, light_dir));
            float ndl2 = fmaxf(0.0f, v3_dot(N, fill_dir));
            float diff = 0.42f + 0.52f * ndl1 + 0.30f * ndl2;

            Vec3 H1 = v3_norm(v3_add(light_dir, V));
            Vec3 H2 = v3_norm(v3_add(fill_dir, V));
            float spec = powf(fmaxf(0.0f, v3_dot(N, H1)), 38.0f) + 0.45f * powf(fmaxf(0.0f, v3_dot(N, H2)), 26.0f);

            float sp = clampf(v_spd[v] / 4.2f, 0.0f, 1.0f);
            float hz = clampf(verts[v].z / 0.80f, 0.0f, 1.0f);
            Vec3 deep = v3(0.05f, 0.33f, 0.66f);
            Vec3 turq = v3(0.11f, 0.72f, 0.93f);
            Vec3 base = v3_add(v3_scale(deep, 1.0f - sp), v3_scale(turq, sp));
            float in_splash_zone = clampf((verts[v].x - 1.30f) / 0.65f, 0.0f, 1.0f);
            float foam = in_splash_zone * clampf((sp - 0.38f) * 1.15f + (hz - 0.28f) * 0.85f, 0.0f, 0.90f);

            Vec3 wc = v3_scale(base, 0.55f + 0.35f * ndl1 + 0.15f * ndl2);
            v_col_w[v] = v3_add(wc, v3_scale(v3(0.65f, 0.88f, 0.98f), foam * 0.30f));

            Vec3 lit = v3_scale(base, diff);
            Vec3 sky = v3(0.62f, 0.88f, 1.0f);
            lit = v3_add(v3_scale(lit, 1.0f - 0.48f * fresnel), v3_scale(sky, 0.48f * fresnel));
            lit = v3_add(v3_scale(lit, 1.0f - foam), v3_scale(v3(0.95f, 0.99f, 1.0f), foam));
            lit = v3_add(lit, v3_scale(v3(1.0f, 1.0f, 1.0f), 0.62f * spec));
            v_col[v] = lit;
        }

        // First pass: back/floor glass walls (plane in {1, 2, 4, 5}) + interior free surface (plane == 0)
        for (size_t t = 0; t < mb.n_tris; t++) {
            uint8_t pl = mb.t_plane[t];
            if (pl == 1 || pl == 2 || pl == 4 || pl == 5) {
                uint32_t a = mb.tris[t * 3 + 0], b = mb.tris[t * 3 + 1], c = mb.tris[t * 3 + 2];
                raster_tri(&cam, rgb, zbuf, verts[a], verts[b], verts[c], v_col_w[a], v_col_w[b], v_col_w[c], 0.84f);
            }
        }
        for (size_t t = 0; t < mb.n_tris; t++) {
            if (mb.t_plane[t] == 0) {
                uint32_t a = mb.tris[t * 3 + 0], b = mb.tris[t * 3 + 1], c = mb.tris[t * 3 + 2];
                raster_tri(&cam, rgb, zbuf, verts[a], verts[b], verts[c], v_col[a], v_col[b], v_col[c], 1.0f);
            }
        }
        // Final pass: front aquarium glass wall (plane == 3, y = -0.505) translucent cutaway!
        for (size_t t = 0; t < mb.n_tris; t++) {
            if (mb.t_plane[t] == 3) {
                uint32_t a = mb.tris[t * 3 + 0], b = mb.tris[t * 3 + 1], c = mb.tris[t * 3 + 2];
                raster_tri(&cam, rgb, zbuf, verts[a], verts[b], verts[c], v_col_w[a], v_col_w[b], v_col_w[c], 0.44f);
            }
        }

        // 4. Glass tank wireframe & MARIN wave-probe staffs (H4 @ x=0.582m, H2 @ x=2.228m)
        Vec3 tw[8] = {
            v3(0.0f, -0.505f, 0.0f), v3(3.22f, -0.505f, 0.0f), v3(3.22f, 0.505f, 0.0f), v3(0.0f, 0.505f, 0.0f),
            v3(0.0f, -0.505f, 1.00f), v3(3.22f, -0.505f, 1.00f), v3(3.22f, 0.505f, 1.00f), v3(0.0f, 0.505f, 1.00f)
        };
        const int tedges[12][2] = {
            {0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4},{0,4},{1,5},{2,6},{3,7}
        };
        for (int e = 0; e < 12; e++) {
            draw_line_3d(&cam, rgb, zbuf, tw[tedges[e][0]], tw[tedges[e][1]], 148, 163, 184, 0.55f, 1);
        }
        // Probe H4 (cyan vertical staff) & H2 (emerald vertical staff)
        draw_line_3d(&cam, rgb, zbuf, v3(0.582f, 0.0f, 0.0f), v3(0.582f, 0.0f, 0.95f), 56, 189, 248, 0.80f, 1);
        draw_line_3d(&cam, rgb, zbuf, v3(2.228f, 0.0f, 0.0f), v3(2.228f, 0.0f, 0.95f), 52, 211, 153, 0.85f, 1);

        // Downsample 2x2 SSAA -> outW x outH PPM
        for (int y = 0; y < outH; y++) {
            for (int x = 0; x < outW; x++) {
                int i00 = (2 * y) * ssW + (2 * x);
                int i10 = i00 + 1;
                int i01 = i00 + ssW;
                int i11 = i01 + 1;
                for (int c = 0; c < 3; c++) {
                    int sum = rgb[i00*3+c] + rgb[i10*3+c] + rgb[i01*3+c] + rgb[i11*3+c];
                    out_rgb[(y * outW + x) * 3 + c] = (uint8_t)((sum + 2) >> 2);
                }
            }
        }
        if (hud_str[0] != '\0') {
            darken_rect(out_rgb, outW, outH, 10, 8, 750, 50, 0.42f);
            darken_rect(out_rgb, outW, outH, 10, outH - 28, 490, 20, 0.45f);
            draw_hud_text(out_rgb, outW, outH, 18, 14, "LAMINATE 3D MARIN DAM-BREAK (INTERFOAM.LAM 89 SLOC | M1 GPU)", 2, 125, 211, 252);
            draw_hud_text(out_rgb, outW, outH, 18, 36, hud_str, 2, 241, 245, 249);
            draw_hud_text(out_rgb, outW, outH, 18, outH - 22, "CYAN: PROBE H4 (0.58m) | GREEN: PROBE H2 (2.23m) | GOLD: MARIN BOX SENSOR P1", 1, 148, 163, 184);
        }
        fp = fopen(ppm_path, "wb");
        if (!fp) {
            fprintf(stderr, "surface_nets_3d: error: cannot open output PPM '%s': %s\n", ppm_path, strerror(errno));
            rc = 5;
            goto cleanup;
        }
        ppm_write_started = 1;
        if (fprintf(fp, "P6\n%d %d\n255\n", outW, outH) < 0 ||
            !checked_fwrite(out_rgb, 1, (size_t)outW * (size_t)outH * 3, fp, ppm_path)) {
            rc = 5;
            goto cleanup;
        }
        if (fclose(fp) != 0) {
            fp = NULL;
            fprintf(stderr, "surface_nets_3d: error: failed closing output PPM '%s': %s\n", ppm_path, strerror(errno));
            rc = 5;
            goto cleanup;
        }
        fp = NULL;
        ppm_write_started = 0;
    }

cleanup:
    if (fi) fclose(fi);
    if (fm) fclose(fm);
    if (fp) fclose(fp);
    if (mesh_write_started) (void)remove(mesh_path);
    if (ppm_write_started) (void)remove(ppm_path);
    free(out_rgb);
    free(v_col_w);
    free(v_col);
    free(zbuf);
    free(rgb);
    free(v_norm);
    free(smooth_deg);
    free(smooth_acc);
    mesh_buffers_free(&mb);
    free(v_wall);
    free(v_spd);
    free(verts);
    free(cube_vid);
    free(speed);
    free(alpha);
    return rc;
}
