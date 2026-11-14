/* Declarations for Shewchuk's adaptive exact predicates in predicates.c (public domain); see README.md. */
#ifndef DARTS_THIRDPARTY_PREDICATES_H
#define DARTS_THIRDPARTY_PREDICATES_H

#ifdef __cplusplus
extern "C" {
#endif

/* Sets the error bounds; call once before any predicate. */
void exactinit(void);
/* Positive if pa, pb, pc are counterclockwise, negative if clockwise, zero if collinear (exact sign). */
double orient2d(double* pa, double* pb, double* pc);
/* Positive if pd lies below the plane through pa, pb, pc (counterclockwise seen from above), negative
   above, zero if coplanar (exact sign); the value is det[pa - pd; pb - pd; pc - pd]. */
double orient3d(double* pa, double* pb, double* pc, double* pd);

#ifdef __cplusplus
}
#endif

#endif /* DARTS_THIRDPARTY_PREDICATES_H */
