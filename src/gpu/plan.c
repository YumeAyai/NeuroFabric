/* One plan format for native C and RV32IM_Zba. No operand evaluation here. */
#include <stdint.h>

typedef struct { uint32_t op, a, b, depth; } Node;
typedef struct { uint32_t n, root; Node nodes[255]; } Plan;
typedef struct { const char *s; Plan *p; int pos, error, nesting; } Parser;

static int digit(char x) { return x >= '0' && x <= '9'; }
static char peek(Parser *x) {
    while (x->s[x->pos]==' ') ++x->pos;
    return x->s[x->pos];
}
static int node(Parser *x, int op, unsigned a, unsigned b) {
    Plan *p=x->p;
    if (x->error || p->n>=255) { x->error=1; return 0; }
    unsigned level=0;
    if (op!='L') {
        unsigned u=p->nodes[a].depth, v=p->nodes[b].depth;
        level=1+(u>v?u:v);
    }
    p->nodes[p->n]=(Node){op,a,b,level};
    return p->n++;
}

static int parse(Parser *x, int min_prec) {
    if (++x->nesting>32) { x->error=1; return 0; }
    int a=0;
    char c=peek(x);
    int start=x->pos;
    if (digit(c)) {
        while (digit(x->s[x->pos])) x->pos++;
        if (x->s[x->pos]=='.' && digit(x->s[x->pos+1])) {
            ++x->pos;
            while (digit(x->s[x->pos])) x->pos++;
        }
        a=node(x,'L',start,x->pos-start);
    } else if (c=='(') {
        x->pos++;
        a=parse(x,1);
        if (peek(x)!=')') x->error=1;
        else ++x->pos;
    } else if (c=='-' || c=='+') {
        x->pos++;
        a=parse(x,3);
        if (c=='-') a=node(x,'n',a,a);
    } else if (c=='g' && x->s[start+1]=='c' && x->s[start+2]=='d' && x->s[start+3]=='(') {
        x->pos+=4;
        a=parse(x,1);
        if (peek(x)!=',') x->error=1;
        else {
            ++x->pos;
            int b=parse(x,1);
            if (peek(x)!=')') x->error=1;
            else ++x->pos;
            a=node(x,'g',a,b);
        }
    } else x->error=1;
    while (!x->error) {
        c=peek(x);
        int len=1;
        if ((c=='*'||c=='/') && x->s[x->pos+1]==c) {
            len=2;
            c=c=='*'?'^':'f';
        } else if (c!='+' && c!='-' && c!='*' && c!='/' && c!='%' && c!='^') break;
        int prec=c=='^'?4:(c=='+'||c=='-')?1:2;
        if (prec<min_prec) break;
        x->pos+=len;
        int b=parse(x,prec+(c!='^'));
        a=node(x,c,a,b);
    }
    --x->nesting;
    return a;
}

int nf_plan(const char *s,Plan *p) {
    Parser x={s,p,0,0,0};
    p->n=0;
    p->root=parse(&x,1);
    if (x.error || peek(&x)) { p->n=0; return 1; }
    return 0;
}

#ifdef __riscv
char calc_in[256] __attribute__((section(".calcin")));
Plan gpu_plan __attribute__((section(".dma")));
int main(void) { return nf_plan(calc_in,&gpu_plan); }
#endif
