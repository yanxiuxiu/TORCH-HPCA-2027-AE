/* 筛选用：从归档目标文件导出原有的 RC 矩阵和四行已知功率向量。完整验证不链接此文件。 */
#include <stdio.h>
#include <stdlib.h>
#include "temperature.h"
static void take(FILE *f, const void *x, size_t k, size_t n) {
    if (!f || fwrite(x,k,n,f)!=n) { perror("rc export"); exit(2); }
}
double __wrap_backward_euler(SuperMatrix *G, diagonal_matrix_t *C, double *T, double *P, double *h, double *Tout) {
    static unsigned step = 0;
    static FILE *f;
    if (!step) {
        NCformat *g=(NCformat *)G->Store;
        int header[] = {C->n, g->nnz};
        f=fopen("rc.bin","wb");
        take(f,header,sizeof(int),2); take(f,g->colptr,sizeof(int),C->n+1);
        take(f,g->rowind,sizeof(int),g->nnz); take(f,g->nzval,sizeof(double),g->nnz);
        take(f,C->vals,sizeof(double),C->n); take(f,T,sizeof(double),C->n);
    }
    if (step==0 || step==1 || step==2 || step==3) take(f,P,sizeof(double),C->n);
    if (step++==3) { if(fclose(f)) exit(2); exit(0); }
    return *h;
}
