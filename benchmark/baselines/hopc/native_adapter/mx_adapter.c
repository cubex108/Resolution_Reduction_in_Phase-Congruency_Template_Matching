/* Minimal REAL numeric-array ABI adapter for the pinned research-only HOPC MEX.
 * This is NOT MATLAB, a general MEX runtime, or a reimplementation of HOPC.
 * No mxArray internals are shared: the original binary accesses arrays only
 * through its seven imported functions. Unsupported requests terminate the
 * isolated worker rather than returning an invalid array.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <windows.h>
#define API __declspec(dllexport)
/* The MEX imports _700 (compatibleArrayDims): dimension integers are 32 bit,
 * even though pointers and size_t in this 64-bit process are 64 bit. */
typedef struct { uint64_t magic; int ndim; int *dims; int cls; void *data; } Array;
#define MAGIC UINT64_C(0x484f50434d584152)
static void fail(const char *s) { fprintf(stderr,"mx_adapter: %s\n",s); fflush(stderr); ExitProcess(71); }
static const Array *check(const Array *a) { if(!a || a->magic!=MAGIC) fail("invalid array"); return a; }
API Array *mxCreateNumericArray_700(int n,const int *dims,int cls,int complex_flag) {
    if(complex_flag || (cls!=6 && cls!=7) || n<0 || n>16 || !dims) fail("unsupported array request");
    Array *a=(Array*)calloc(1,sizeof(Array)); if(!a) fail("allocation failed");
    a->ndim=n<2?2:n; a->dims=(int*)calloc(a->ndim,sizeof(int)); if(!a->dims) fail("allocation failed");
    size_t count=1; for(int i=0;i<a->ndim;i++) {int v=i<n?dims[i]:1; if(v<0)fail("negative dimension");a->dims[i]=v; if(v && count>SIZE_MAX/v) fail("overflow");count*=v;}
    while(a->ndim>2 && a->dims[a->ndim-1]==1) a->ndim--;
    if(count>SIZE_MAX/(cls==6?8:4)) fail("overflow");
    a->data=calloc(count?count:1,cls==6?8:4);if(!a->data)fail("allocation failed");a->cls=cls;a->magic=MAGIC;return a;
}
API int mxGetClassID(const Array *a) {return check(a)->cls;}
API double mxGetScalar(const Array *a) {a=check(a);return a->cls==6?*(double*)a->data:*(float*)a->data;}
API unsigned char mxIsClass(const Array *a,const char *s) {a=check(a);return (a->cls==6 && !strcmp(s,"double")) || (a->cls==7 && !strcmp(s,"single"));}
API int mxGetNumberOfDimensions_700(const Array *a) {return check(a)->ndim;}
API const int *mxGetDimensions_700(const Array *a) {return check(a)->dims;}
API void *mxGetData(const Array *a) {return check(a)->data;}
API void adapterDestroyArray(Array *a) {check(a);a->magic=0;free(a->dims);free(a->data);free(a);}
