#ifndef SENTRY_PLATE_ZONES_H
#define SENTRY_PLATE_ZONES_H

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

/* The first vertex of each normalized polygon carries its vertex count. */
typedef struct { double x, y; int polygon_size; } PlateVertex;
typedef struct { pthread_mutex_t mutex; int count; PlateVertex *vertices; } PlateZones;

static inline void plate_zones_init(PlateZones *zones) {
    pthread_mutex_init(&zones->mutex, NULL);
    zones->count = -1;  /* full frame until a camera configuration is applied */
    zones->vertices = NULL;
}

static inline int plate_zones_replace(PlateZones *zones, const PlateVertex *vertices, int count) {
    PlateVertex *copy = NULL;
    if (count > 0) {
        copy = malloc((size_t)count * sizeof *copy);
        if (!copy) return 0;
        memcpy(copy, vertices, (size_t)count * sizeof *copy);
    }
    pthread_mutex_lock(&zones->mutex);
    PlateVertex *old = zones->vertices;
    zones->vertices = copy;
    zones->count = count;
    pthread_mutex_unlock(&zones->mutex);
    free(old);
    return 1;
}

static inline int plate_zone_accepts(PlateZones *zones, double x1, double y1, double x2, double y2,
                                    int width, int height) {
    if (width <= 0 || height <= 0) return 0;
    double x = (x1 + x2) / (2.0 * width);
    double y = (y1 + y2) / (2.0 * height);
    pthread_mutex_lock(&zones->mutex);
    int eligible = zones->count < 0;
    for (int start = 0; !eligible && start < zones->count;) {
        const PlateVertex *poly = zones->vertices + start;
        int size = poly[0].polygon_size;
        if (size < 3 || size > zones->count - start) break;
        /* Match the event worker's inside() convention, including points on edges. */
        for (int i = 0, j = size - 1; i < size; j = i++) {
            if ((poly[i].y > y) != (poly[j].y > y) &&
                x < (poly[j].x - poly[i].x) * (y - poly[i].y) / (poly[j].y - poly[i].y) + poly[i].x)
                eligible = !eligible;
        }
        start += size;
    }
    pthread_mutex_unlock(&zones->mutex);
    return eligible;
}
#endif
