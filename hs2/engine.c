/* 6x6 Rush Hour, 한 번 밀기 = 비용 1. 연결 성분 열거, 특징 계산, 수식 평가, A*.
   이동 순서와 특징 정의는 vendor/heurishift1의 파이썬 구현과 같아야 한다(tests/test_engine.py). */
#define _POSIX_C_SOURCE 199309L
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#define API __declspec(dllexport)
#else
#include <time.h>
#define API __attribute__((visibility("default")))
#endif

enum { N = 6, EXIT_ROW = 2, MAX_CARS = 18, FEATURES = 6, STACK = 64 };
enum { E_LIMIT = -1, E_MEMORY = -2, E_NONFINITE = -3, E_UNSOLVED = -4, E_INPUT = -5 };
/* 연산 코드는 hs2/formula.py와 짝을 이룬다. */
enum { CONST_, VAR, ADD, SUB, MUL, DIV, MIN_, MAX_, ABS_, SQUARE, SQRTABS, LOGABS1 };

typedef uint64_t U;
typedef uint32_t I;

typedef struct {
    int n, vertical[MAX_CARS], length[MAX_CARS], base[MAX_CARS], n_vertical;
    int cell[MAX_CARS][N], displacement[MAX_CARS][N];
    U weight[MAX_CARS], mask[MAX_CARS][N], size;
} Board;

typedef struct { const int32_t *code; const double *value; int length, uses; } Formula;

static uint64_t now_ns(void) {
#ifdef _WIN32
    LARGE_INTEGER c, f;
    QueryPerformanceCounter(&c);
    QueryPerformanceFrequency(&f);
    return (uint64_t)((double)c.QuadPart * 1e9 / (double)f.QuadPart);
#else
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
#endif
}

/* cars: 차량마다 (세로 여부, 줄, 길이). 0번이 목표 차량이다. */
static int make_board(Board *b, int n, const uint8_t *cars) {
    if (n < 1 || n > MAX_CARS || cars[0] || cars[1] != EXIT_ROW || cars[2] != 2) return 0;
    memset(b, 0, sizeof *b);
    b->n = n;
    b->size = 1;
    for (int i = 0; i < n; i++) {
        int v = cars[3*i], lane = cars[3*i+1], len = cars[3*i+2];
        if (v > 1 || lane >= N || len < 2 || len > 3) return 0;
        b->vertical[i] = v;
        b->length[i] = len;
        b->base[i] = N - len + 1;
        b->weight[i] = b->size;
        b->size *= b->base[i];
        b->n_vertical += v;
        for (int x = 0; x < N; x++) b->cell[i][x] = v ? x*N + lane : lane*N + x;
        for (int p = 0; p < b->base[i]; p++) {
            for (int j = 0; j < len; j++) b->mask[i][p] |= (U)1 << b->cell[i][p+j];
            if (v) {   /* 출구 행을 비우는 최소 변위. 위쪽 끝 자리와 아래쪽 끝 자리 중 가까운 쪽 */
                int up = EXIT_ROW - len, down = EXIT_ROW + 1, best = 1 << 20;
                if (up >= 0) best = abs(up - p);
                if (down <= N - len && abs(down - p) < best) best = abs(down - p);
                b->displacement[i][p] = best == 1 << 20 ? 0 : best;
            }
        }
    }
    return 1;
}

static U decode(const Board *b, U key, int *pos) {
    U full = 0;
    for (int i = 0; i < b->n; i++) {
        pos[i] = (int)(key % b->base[i]);
        key /= b->base[i];
        full |= b->mask[i][pos[i]];
    }
    return full;
}

static int is_goal(U key) { return key % (N-1) == N-2; }

static int popcount(I x) { return __builtin_popcount(x); }

/* 1편 Heuristics.H4의 clear. 집합을 비트로 나타낸다. */
static I h4_clear(const Board *b, const int *pos, const int8_t *grid, int i, U forbidden, I seen) {
    if (seen >> i & 1) return seen;
    I base = seen | (I)1 << i, best = 0;
    int start = pos[i], len = b->length[i], first = -1, last = -1, found = 0;
    for (int x = 0; x < N; x++)
        if (forbidden >> b->cell[i][x] & 1) { if (first < 0) first = x; last = x; }
    int dests[2] = {first - len, last + 1};
    for (int t = 0; t < 2; t++) {
        int dest = dests[t];
        if (dest < 0 || dest + len > N) continue;
        int from = dest < start ? start-1 : start+len, step = dest < start ? -1 : 1;
        int count = dest < start ? start - dest : dest - start;
        U swept = 0;
        for (int c = 0; c < count; c++) swept |= (U)1 << b->cell[i][from + c*step];
        I choice = base;
        for (int c = 0; c < count; c++) {
            int j = grid[b->cell[i][from + c*step]];
            if (j > 0 && !(choice >> j & 1)) choice = h4_clear(b, pos, grid, j, swept, choice);
        }
        if (!found || popcount(choice) < popcount(best)) { best = choice; found = 1; }
        if (popcount(best) == popcount(base)) break;
    }
    return found ? best : base;
}

/* 0 출구 거리, 1 직접 방해, 2 H3-직접 방해, 3 변위 합, 4 세로 차량 수, 5 H4 */
static void features(const Board *b, U key, int uses, double *out) {
    int pos[MAX_CARS], x = (int)(key % (N-1));
    out[0] = N-2 - x;
    out[4] = b->n_vertical;
    if (!(uses & (1<<1 | 1<<2 | 1<<3 | 1<<5))) return;
    decode(b, key, pos);
    U corridor = 0;
    for (int c = x+2; c < N; c++) corridor |= (U)1 << b->cell[0][c];
    I direct = 0;
    int displacement = 0;
    for (int i = 1; i < b->n; i++)
        if (b->mask[i][pos[i]] & corridor) {
            direct |= (I)1 << i;
            if (b->vertical[i]) displacement += b->displacement[i][pos[i]];
            else if (x+2 - b->length[i] >= 0) displacement += pos[i] - (x+2 - b->length[i]);
        }
    int blockers = popcount(direct);
    out[1] = blockers;
    out[3] = displacement;
    if (!(uses & (1<<2 | 1<<5))) return;
    int8_t grid[N*N];
    memset(grid, -1, sizeof grid);
    for (int i = 0; i < b->n; i++)
        for (int j = 0; j < b->length[i]; j++) grid[b->cell[i][pos[i]+j]] = (int8_t)i;
    if (uses & 1<<2) {
        I seen = direct, todo = direct;
        while (todo) {
            int i = __builtin_ctz(todo);
            todo &= todo-1;
            int ends[2] = {pos[i]-1, pos[i]+b->length[i]};
            for (int t = 0; t < 2; t++) if (ends[t] >= 0 && ends[t] < N) {
                int j = grid[b->cell[i][ends[t]]];
                if (j > 0 && !(seen >> j & 1)) { seen |= (I)1 << j; todo |= (I)1 << j; }
            }
        }
        out[2] = popcount(seen) - blockers;
    }
    if (uses & 1<<5) {
        I counted = 1;
        if (!is_goal(key))
            for (int c = x+2; c < N; c++) {
                int j = grid[b->cell[0][c]];
                if (j > 0) counted = h4_clear(b, pos, grid, j, corridor, counted);
            }
        out[5] = is_goal(key) ? 0 : popcount(counted);
    }
}

/* SymbolicRegression.jl처럼 중간값이 하나라도 유한하지 않으면 NaN이다. */
static double evaluate(const Formula *f, const double *x) {
    double s[STACK];
    int top = -1;
    for (int i = 0; i < f->length; i++) {
        int op = f->code[i];
        double v, r;
        if (op == CONST_) { s[++top] = f->value[i]; continue; }
        if (op == VAR) { s[++top] = x[(int)f->value[i]]; continue; }
        if (op <= MAX_) {
            r = s[top--]; v = s[top];
            switch (op) {
                case ADD: v = v + r; break;
                case SUB: v = v - r; break;
                case MUL: v = v * r; break;
                case DIV: v = v / r; break;
                case MIN_: v = r < v ? r : v; break;
                default: v = r > v ? r : v;
            }
        } else {
            v = s[top];
            switch (op) {
                case ABS_: v = fabs(v); break;
                case SQUARE: v = v * v; break;
                case SQRTABS: v = sqrt(fabs(v)); break;
                default: v = log1p(fabs(v));
            }
        }
        if (!isfinite(v)) return NAN;
        s[top] = v;
    }
    return s[0];
}

static double heuristic(const Board *b, const Formula *f, int rounded, U key) {
    double x[FEATURES] = {0};
    if (is_goal(key)) return 0;
    features(b, key, f->uses, x);
    double v = evaluate(f, x);
    if (v <= 0) return 0;   /* NaN은 여기서 걸리지 않는다. */
    return rounded ? floor(v + 0.5) : v;
}

typedef struct { U key; double h; I g, parent; } Node;
typedef struct { double f, h; I serial, g, node; } Entry;
typedef struct {
    Node *nodes; I *slots, count, cap;   /* 0번 칸은 비워 두고 slots의 0은 빈칸이다. */
    Entry *heap; size_t queued, heap_cap;
    int fifo;
} Search;

static I locate(const Search *s, U key) {
    I mask = 2*s->cap - 1, at = (I)((key * UINT64_C(11400714819323198485)) >> 32) & mask;
    while (s->slots[at] && s->nodes[s->slots[at]].key != key) at = (at+1) & mask;
    return at;
}

static int grow_nodes(Search *s) {
    I cap = s->cap ? 2*s->cap : 1024;
    if (cap > 1u << 29) return 0;
    Node *nodes = realloc(s->nodes, cap * sizeof *nodes);
    if (!nodes) return 0;
    s->nodes = nodes;
    I *slots = calloc((size_t)2*cap, sizeof *slots);
    if (!slots) return 0;
    free(s->slots);
    s->slots = slots;
    s->cap = cap;
    for (I i = 1; i <= s->count; i++) s->slots[locate(s, nodes[i].key)] = i;
    return 1;
}

/* 우선순위 (g + w*h, h, 삽입 순서). fifo면 h를 빼고 비교한다. */
static int earlier(const Search *s, const Entry *a, const Entry *b) {
    if (a->f != b->f) return a->f < b->f;
    if (!s->fifo && a->h != b->h) return a->h < b->h;
    return a->serial < b->serial;
}

static int push(Search *s, Entry e) {
    if (s->queued + 1 >= s->heap_cap) {
        size_t cap = s->heap_cap ? 2*s->heap_cap : 1024;
        Entry *heap = realloc(s->heap, cap * sizeof *heap);
        if (!heap) return 0;
        s->heap = heap;
        s->heap_cap = cap;
    }
    size_t i = ++s->queued;
    for (; i > 1 && earlier(s, &e, &s->heap[i/2]); i /= 2) s->heap[i] = s->heap[i/2];
    s->heap[i] = e;
    return 1;
}

static Entry pop(Search *s) {
    Entry top = s->heap[1], last = s->heap[s->queued--];
    size_t i = 1;
    while (2*i <= s->queued) {
        size_t j = 2*i;
        if (j < s->queued && earlier(s, &s->heap[j+1], &s->heap[j])) j++;
        if (!earlier(s, &s->heap[j], &last)) break;
        s->heap[i] = s->heap[j];
        i = j;
    }
    if (s->queued) s->heap[i] = last;
    return top;
}

static int astar(const Board *b, U start, const Formula *f, double w, int fifo, int rounded,
                 I limit, I *expanded, U *path, int path_cap) {
    Search s = {0};
    s.fifo = fifo;
    int answer = E_MEMORY;
    I serial = 0;
    *expanded = 0;
    if (!grow_nodes(&s)) goto done;
    double h0 = heuristic(b, f, rounded, start);
    if (isnan(h0)) { answer = E_NONFINITE; goto done; }
    s.nodes[1] = (Node){start, h0, 0, 0};
    s.count = 1;
    s.slots[locate(&s, start)] = 1;
    if (!push(&s, (Entry){w*h0, h0, serial++, 0, 1})) goto done;
    while (s.queued) {
        Entry e = pop(&s);
        if (e.g != s.nodes[e.node].g) continue;
        U key = s.nodes[e.node].key;
        if (is_goal(key)) {
            answer = (int)e.g;
            if (path && answer < path_cap)
                for (I id = e.node, r = e.g + 1; r-- > 0; id = s.nodes[id].parent)
                    path[r] = s.nodes[id].key;
            goto done;
        }
        if (*expanded >= limit) { answer = E_LIMIT; goto done; }
        ++*expanded;
        int pos[MAX_CARS];
        U full = decode(b, key, pos);
        I g = e.g + 1;
        for (int i = 0; i < b->n; i++) {
            U rest = full ^ b->mask[i][pos[i]];
            for (int step = -1; step <= 1; step += 2)
                for (int q = pos[i]+step; q >= 0 && q < b->base[i] && !(rest & b->mask[i][q]); q += step) {
                    U k = key + (U)((int64_t)(q - pos[i]) * (int64_t)b->weight[i]);
                    I slot = locate(&s, k), id = s.slots[slot];
                    if (id) {
                        if (s.nodes[id].g <= g) continue;
                        s.nodes[id].g = g;
                        s.nodes[id].parent = e.node;
                    } else {
                        if (s.count + 1 >= s.cap) {
                            if (!grow_nodes(&s)) goto done;
                            slot = locate(&s, k);
                        }
                        double h = heuristic(b, f, rounded, k);
                        if (isnan(h)) { answer = E_NONFINITE; goto done; }
                        id = ++s.count;
                        s.nodes[id] = (Node){k, h, g, e.node};
                        s.slots[slot] = id;
                    }
                    double h = s.nodes[id].h;
                    if (!push(&s, (Entry){(double)g + w*h, h, serial++, g, id})) goto done;
                }
        }
    }
    answer = E_UNSOLVED;
done:
    free(s.nodes);
    free(s.slots);
    free(s.heap);
    return answer;
}

/* 문제 count개 x 가중치 nw개. cost는 해의 길이 또는 음수 오류 코드, ns는 보드 준비를 포함한 시간이다. */
API int hs_solve(int n, int count, const uint8_t *cars, const U *start,
                 const int32_t *code, const double *value, int length, int uses,
                 const double *w, int nw, int fifo, int rounded, I limit,
                 int32_t *cost, I *expanded, U *ns) {
    Formula f = {code, value, length, uses};
    for (int i = 0; i < count; i++)
        for (int j = 0; j < nw; j++) {
            Board b;
            U begin = now_ns();
            if (!make_board(&b, n, cars + 3*n*i) || start[i] >= b.size) return E_INPUT;
            cost[i*nw+j] = astar(&b, start[i], &f, w[j], fifo, rounded, limit,
                                 &expanded[i*nw+j], 0, 0);
            ns[i*nw+j] = now_ns() - begin;
        }
    return 0;
}

API int hs_path(int n, const uint8_t *cars, U start, const int32_t *code, const double *value,
                int length, int uses, double w, int fifo, int rounded, I limit,
                I *expanded, U *path, int cap) {
    Formula f = {code, value, length, uses};
    Board b;
    if (!make_board(&b, n, cars) || start >= b.size) return E_INPUT;
    return astar(&b, start, &f, w, fifo, rounded, limit, expanded, path, cap);
}

API int hs_features(int n, const uint8_t *cars, const U *keys, int count, double *out) {
    Board b;
    if (!make_board(&b, n, cars)) return E_INPUT;
    for (int i = 0; i < count; i++) {
        if (keys[i] >= b.size) return E_INPUT;
        features(&b, keys[i], (1<<FEATURES)-1, out + FEATURES*i);
    }
    return 0;
}

API void hs_eval(const int32_t *code, const double *value, int length,
                 const double *x, int width, int count, double *out) {
    Formula f = {code, value, length, 0};
    for (int i = 0; i < count; i++) out[i] = evaluate(&f, x + (size_t)width*i);
}

/* 성분 열거 뒤 모든 목표에서 동시에 역방향 BFS. 결과는 hs_free로 푼다. */
API int hs_component(int n, const uint8_t *cars, U start, U **keys, I **distance) {
    Board b;
    Search s = {0};
    I *queue = 0, *dist = 0;
    U *out = 0;
    int answer = E_MEMORY;
    if (!make_board(&b, n, cars) || start >= b.size) return E_INPUT;
    if (!grow_nodes(&s)) goto done;
    s.nodes[1].key = start;
    s.count = 1;
    s.slots[locate(&s, start)] = 1;
    for (int pass = 0; pass < 2; pass++) {
        I head = 0, tail = 0;
        if (pass) {
            queue = malloc(s.count * sizeof *queue);
            dist = malloc(s.count * sizeof *dist);
            if (!queue || !dist) goto done;
            for (I i = 0; i < s.count; i++) {
                dist[i] = is_goal(s.nodes[i+1].key) ? 0 : UINT32_MAX;
                if (!dist[i]) queue[tail++] = i+1;
            }
        }
        while (head < (pass ? tail : s.count)) {
            I id = pass ? queue[head] : head+1;
            head++;
            int pos[MAX_CARS];
            U key = s.nodes[id].key, full = decode(&b, key, pos);
            for (int i = 0; i < b.n; i++) {
                U rest = full ^ b.mask[i][pos[i]];
                for (int step = -1; step <= 1; step += 2)
                    for (int q = pos[i]+step; q >= 0 && q < b.base[i] && !(rest & b.mask[i][q]); q += step) {
                        U k = key + (U)((int64_t)(q - pos[i]) * (int64_t)b.weight[i]);
                        I slot = locate(&s, k), other = s.slots[slot];
                        if (pass) {
                            if (dist[other-1] == UINT32_MAX) {
                                dist[other-1] = dist[id-1] + 1;
                                queue[tail++] = other;
                            }
                        } else if (!other) {
                            if (s.count + 1 >= s.cap) {
                                if (!grow_nodes(&s)) goto done;
                                slot = locate(&s, k);
                            }
                            s.nodes[++s.count].key = k;
                            s.slots[slot] = s.count;
                        }
                    }
            }
        }
        if (pass && tail != s.count) { answer = E_UNSOLVED; goto done; }
    }
    out = malloc(s.count * sizeof *out);
    if (!out) goto done;
    for (I i = 0; i < s.count; i++) out[i] = s.nodes[i+1].key;
    *keys = out;
    *distance = dist;
    dist = 0;
    answer = (int)s.count;
done:
    free(s.nodes);
    free(s.slots);
    free(queue);
    free(dist);
    return answer;
}

API void hs_free(void *p) { free(p); }
