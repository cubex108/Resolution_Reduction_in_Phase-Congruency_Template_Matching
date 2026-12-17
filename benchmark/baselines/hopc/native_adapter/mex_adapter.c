/* Only the error interface imported by the pinned original HOPC MEX. */
#include <stdio.h>
#include <windows.h>
__declspec(dllexport) void mexErrMsgTxt(const char *s) {
    fprintf(stderr,"official HOPC MEX error: %s\n",s?s:"(null)");fflush(stderr);ExitProcess(70);
}
