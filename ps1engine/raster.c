/* Software rasterizer with the visual rules of the PlayStation 1. No GPU, no dependencies.
 *
 *  - vertices land on whole pixels (snap), so they tremble
 *  - textures are interpolated almost without perspective (affine), so they warp
 *  - 15-bit color, with the 4x4 ordered dither the console applied before the cut
 *
 * It is not an emulator: it has a depth buffer and one shadow map, which the console did not.
 * The function keeps no state between calls, so several frames can be drawn at the same time.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define SM 1536                    /* side of the shadow map */
#define NEAR_W .08f
enum { SOLID = 0, ADD = 1, BLEND = 2, SKY = 3 };
enum { FOG_R, FOG_G, FOG_B, FOG_DENSITY, EXPOSURE, VIGNETTE, AFFINE, DITHER };

typedef struct { float x, y, z, w, u, v, base[3], sun[3], pos[3]; } Vertex;

static const int BAYER[4][4] = {{-4, 0, -3, 1}, {2, -2, 3, -1}, {-3, 1, -4, 0}, {3, -1, 2, -2}};

static void lerp_vertex(Vertex *out, const Vertex *a, const Vertex *b, float t) {
  float *o = (float *)out;
  const float *p = (const float *)a, *q = (const float *)b;
  for (int i = 0; i < (int)(sizeof(Vertex) / sizeof(float)); i++) o[i] = p[i] + (q[i] - p[i]) * t;
}
static inline void transform(const float *m, const float *p, float *o) {
  for (int i = 0; i < 4; i++) o[i] = m[i * 4] * p[0] + m[i * 4 + 1] * p[1] + m[i * 4 + 2] * p[2] + m[i * 4 + 3];
}
static inline float min3(float a, float b, float c) { return fminf(a, fminf(b, c)); }
static inline float max3(float a, float b, float c) { return fmaxf(a, fmaxf(b, c)); }
static inline int first(float v, int size) { return (int)fminf((float)size, fmaxf(0, floorf(v))); }
static inline int last(float v, int size) { return (int)fmaxf(-1, fminf((float)(size - 1), ceilf(v))); }
/* texel at (u, v), repeating the texture. info = offset, width, height */
static inline const uint8_t *texel(const uint8_t *data, const int *info, float u, float v) {
  int w = info[1], h = info[2];
  int x = ((int)floorf(u * w) % w + w) % w, y = ((int)floorf(v * h) % h + h) % h;
  return data + info[0] + (y * w + x) * 4;
}
/* Two triangles that share an edge walk it in opposite directions: exactly one of them owns the pixels on it.
 * Without this, transparent shapes are painted twice along the diagonal. */
static inline int owns_edge(const Vertex *p, const Vertex *q, float area) {
  float dx = q->x - p->x, dy = q->y - p->y;
  if (area < 0) { dx = -dx; dy = -dy; }
  return dy < 0 || (dy == 0 && dx > 0);
}

static void draw_shadow_map(float *map, int n, const float *pos, const float *uv, const int *tex, const int *mode,
                            const float *sun_matrix, const uint8_t *texels, const int *tex_info) {
  for (int i = 0; i < SM * SM; i++) map[i] = 1e9f;
  for (int t = 0; t < n; t++) {
    if (mode[t] != SOLID) continue;
    float q[3][4];
    for (int k = 0; k < 3; k++) {
      transform(sun_matrix, pos + t * 9 + k * 3, q[k]);
      q[k][0] = (q[k][0] * .5f + .5f) * SM;
      q[k][1] = (q[k][1] * .5f + .5f) * SM;
    }
    float area = (q[1][0] - q[0][0]) * (q[2][1] - q[0][1]) - (q[2][0] - q[0][0]) * (q[1][1] - q[0][1]);
    if (fabsf(area) < 1e-6f) continue;
    int x0 = first(min3(q[0][0], q[1][0], q[2][0]), SM), x1 = last(max3(q[0][0], q[1][0], q[2][0]), SM);
    int y0 = first(min3(q[0][1], q[1][1], q[2][1]), SM), y1 = last(max3(q[0][1], q[1][1], q[2][1]), SM);
    const float *U = uv + t * 6;
    for (int y = y0; y <= y1; y++)
      for (int x = x0; x <= x1; x++) {
        float px = x + .5f, py = y + .5f;
        float a = ((q[1][0] - px) * (q[2][1] - py) - (q[2][0] - px) * (q[1][1] - py)) / area;
        float b = ((q[2][0] - px) * (q[0][1] - py) - (q[0][0] - px) * (q[2][1] - py)) / area, c = 1 - a - b;
        if (a < 0 || b < 0 || c < 0) continue;
        float z = a * q[0][2] + b * q[1][2] + c * q[2][2];
        if (z >= map[y * SM + x]) continue;
        if (texel(texels, tex_info + tex[t] * 3, a * U[0] + b * U[2] + c * U[4], a * U[1] + b * U[3] + c * U[5])[3] < 128) continue;
        map[y * SM + x] = z;
      }
  }
}

/* 0 to 1: how much sun reaches a point (average of 9 texels) */
static float sunlight(const float *map, const float *sun_matrix, const float *p) {
  float q[4], lit = 0;
  transform(sun_matrix, p, q);
  float fx = (q[0] * .5f + .5f) * SM, fy = (q[1] * .5f + .5f) * SM;
  if (!(fx > 2 && fy > 2 && fx < SM - 2 && fy < SM - 2)) return 1;      /* outside the shadow area */
  int sx = (int)fx, sy = (int)fy;
  for (int dy = -1; dy <= 1; dy++)
    for (int dx = -1; dx <= 1; dx++) lit += map[(sy + dy) * SM + sx + dx] > q[2] - .004f;
  return lit / 9;
}

#ifdef _WIN32
__declspec(dllexport)
#endif
/* n triangles. pos: 9 floats each; uv: 6; base and sun (light per vertex): 9 each. Returns 0, or 1 without memory. */
int ps1_render(int W, int H, int n, const float *pos, const float *uv, const float *base, const float *sun, const int *tex,
               const int *mode, const float *view, const float *sun_matrix, const uint8_t *texels, const int *tex_info,
               const float *cfg, float snap, uint8_t *out) {
  float *depth = malloc(sizeof(float) * W * H), *color = malloc(sizeof(float) * W * H * 3), *map = malloc(sizeof(float) * SM * SM);
  if (!depth || !color || !map) { free(depth); free(color); free(map); return 1; }
  for (int i = 0; i < W * H; i++) {
    depth[i] = 1e9f;
    for (int j = 0; j < 3; j++) color[i * 3 + j] = cfg[FOG_R + j];
  }
  draw_shadow_map(map, n, pos, uv, tex, mode, sun_matrix, texels, tex_info);

  for (int pass = 0; pass < 2; pass++)                                  /* solid first, transparent after */
    for (int t = 0; t < n; t++) {
      int m = mode[t], blended = m == ADD || m == BLEND;
      if (blended != pass) continue;
      Vertex in[3], poly[5];
      for (int k = 0; k < 3; k++) {
        float o[4];
        Vertex *v = in + k;
        transform(view, pos + t * 9 + k * 3, o);
        v->x = o[0]; v->y = o[1]; v->z = o[2]; v->w = o[3];
        v->u = uv[t * 6 + k * 2]; v->v = uv[t * 6 + k * 2 + 1];
        for (int j = 0; j < 3; j++) {
          v->base[j] = base[t * 9 + k * 3 + j];
          v->sun[j] = sun[t * 9 + k * 3 + j];
          v->pos[j] = pos[t * 9 + k * 3 + j];
        }
      }
      int np = 0;                                                       /* clip against the near plane */
      for (int k = 0; k < 3; k++) {
        Vertex *a = in + k, *b = in + (k + 1) % 3;
        if (a->w >= NEAR_W) poly[np++] = *a;
        if ((a->w >= NEAR_W) != (b->w >= NEAR_W)) lerp_vertex(poly + np++, a, b, (NEAR_W - a->w) / (b->w - a->w));
      }
      if (np < 3) continue;
      for (int k = 0; k < np; k++) {
        poly[k].x = (poly[k].x / poly[k].w * .5f + .5f) * W;
        poly[k].y = (.5f - poly[k].y / poly[k].w * .5f) * H;
        if (m != SKY && snap > 0) {
          poly[k].x = floorf(poly[k].x / snap + .5f) * snap;
          poly[k].y = floorf(poly[k].y / snap + .5f) * snap;
        }
      }
      const int *info = tex_info + tex[t] * 3;
      for (int f = 1; f + 1 < np; f++) {
        Vertex *A = poly, *B = poly + f, *C = poly + f + 1;
        float area = (B->x - A->x) * (C->y - A->y) - (C->x - A->x) * (B->y - A->y);
        if (fabsf(area) < 1e-5f) continue;
        float side = area < 0 ? -1.f : 1.f, size = fabsf(area);
        int own_a = !blended || owns_edge(B, C, area), own_b = !blended || owns_edge(C, A, area), own_c = !blended || owns_edge(A, B, area);
        int x0 = first(min3(A->x, B->x, C->x), W), x1 = last(max3(A->x, B->x, C->x), W);
        int y0 = first(min3(A->y, B->y, C->y), H), y1 = last(max3(A->y, B->y, C->y), H);
        float ia = 1 / A->w, ib = 1 / B->w, ic = 1 / C->w;
        for (int y = y0; y <= y1; y++)
          for (int x = x0; x <= x1; x++) {
            float px = x + .5f, py = y + .5f;
            /* snapped corners make these three exact, so a pixel on an edge gives a true zero */
            float ea = ((B->x - px) * (C->y - py) - (C->x - px) * (B->y - py)) * side;
            float eb = ((C->x - px) * (A->y - py) - (A->x - px) * (C->y - py)) * side;
            float ec = ((A->x - px) * (B->y - py) - (B->x - px) * (A->y - py)) * side;
            if (ea < 0 || eb < 0 || ec < 0 || (ea == 0 && !own_a) || (eb == 0 && !own_b) || (ec == 0 && !own_c)) continue;
            float a = ea / size, b = eb / size, c = 1 - a - b;
            float iw = a * ia + b * ib + c * ic, w = m == SKY ? 1e8f : 1 / iw;
            int i = y * W + x;
            if (w >= depth[i]) continue;
            float pa = a * ia / iw, pb = b * ib / iw, pc = c * ic / iw; /* with perspective */
            float k = m == SKY ? 0 : cfg[AFFINE];                       /* and how far from it the texture goes */
            float ka = pa + (a - pa) * k, kb = pb + (b - pb) * k, kc = pc + (c - pc) * k;
            const uint8_t *T = texel(texels, info, ka * A->u + kb * B->u + kc * C->u, ka * A->v + kb * B->v + kc * C->v);
            if (m != BLEND && T[3] < 128) continue;
            float lit = 1;
            if (m == SOLID) {
              float p[3];
              for (int j = 0; j < 3; j++) p[j] = pa * A->pos[j] + pb * B->pos[j] + pc * C->pos[j];
              lit = sunlight(map, sun_matrix, p);
            }
            float fog = m == SKY ? 0 : 1 - expf(-powf(w * cfg[FOG_DENSITY], 2));
            float alpha = m == BLEND ? T[3] / 255.f * (pa * A->sun[0] + pb * B->sun[0] + pc * C->sun[0]) * (1 - fog) : 1;
            for (int j = 0; j < 3; j++) {
              float L = pa * A->base[j] + pb * B->base[j] + pc * C->base[j], *dst = color + i * 3 + j;
              if (m == SOLID) L += lit * (pa * A->sun[j] + pb * B->sun[j] + pc * C->sun[j]);
              float o = T[j] / 255.f * L;
              if (m == ADD) *dst += o * (1 - fog);
              else if (m == BLEND) *dst += (o - *dst) * alpha;
              else *dst = o + (cfg[FOG_R + j] - o) * fog;
            }
            if (!blended) depth[i] = w;
          }
      }
    }

  for (int y = 0; y < H; y++)
    for (int x = 0; x < W; x++) {
      float vx = (x - W * .5f) / (W * .5f), vy = (y - H * .5f) / (H * .5f);
      float shade = 1 - cfg[VIGNETTE] * powf((vx * vx + vy * vy) * .5f, 1.3f);
      for (int j = 0; j < 3; j++) {
        float c = fmaxf(0, color[(y * W + x) * 3 + j] * shade * cfg[EXPOSURE]);
        c = fminf(1, c / (1 + .12f * c) * 1.1f);
        int q = (int)(c * 255.f) + (int)(BAYER[y & 3][x & 3] * cfg[DITHER]);
        q = (q < 0 ? 0 : q > 255 ? 255 : q) >> 3;
        out[(y * W + x) * 3 + j] = (uint8_t)((q << 3) | (q >> 2));
      }
    }
  free(depth); free(color); free(map);
  return 0;
}
