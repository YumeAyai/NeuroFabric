#include <metal_stdlib>
using namespace metal;

int skip_space(device const int *src, int length, int i) {
    while(i<length && (src[i]==' ' || src[i]=='\n' || src[i]=='\r' || src[i]=='\t')) i++;
    return i;
}

bool is_alpha(int c) { return (c>='a'&&c<='z') || (c>='A'&&c<='Z') || c=='_'; }
bool is_digit(int c) { return c>='0'&&c<='9'; }

// Expression grammar: integer literals, declared scalar names, parentheses,
// and + - * / %. `kind`: 0 literal, 1 generated temp, 2 local scalar.
bool parse_expression(device const int *src, int length, thread int &i,
                      thread int *local_names, thread int *local_lens, int nlocals,
                      device int *records, thread int &count,
                      thread int &result_kind, thread int &result_value) {
    int post_kind[256], post_value[256], operators[256];
    int post_count=0, top=0;
    bool expect_value=true;
    while(i<length) {
        i=skip_space(src,length,i);
        int c=src[i];
        if(c==';' || (c==')' && top==0)) break;
        if(is_digit(c)) {
            if(!expect_value || post_count>=255)return false;
            int value=0;
            while(i<length && is_digit(src[i])) { value=value*10+src[i]-'0'; i++; }
            post_kind[post_count]=0;post_value[post_count++]=value;expect_value=false;continue;
        }
        if(is_alpha(c)) {
            if(!expect_value || post_count>=255)return false;
            int start=i;
            while(i<length && (is_alpha(src[i]) || is_digit(src[i])))i++;
            int found=-1, len=i-start;
            for(int n=0;n<nlocals;n++) {
                bool same=local_lens[n]==len;
                for(int j=0;j<len && j<16;j++)same=same && local_names[n*16+j]==src[start+j];
                if(same)found=n;
            }
            if(found<0)return false;
            post_kind[post_count]=2;post_value[post_count++]=found;expect_value=false;continue;
        }
        if(c=='(') { if(!expect_value || top>=255)return false;operators[top++]=-1;i++;continue; }
        if(c==')') {
            if(expect_value)return false;
            while(top>0 && operators[top-1]!=-1) { post_kind[post_count]=1;post_value[post_count++]=operators[--top]; }
            if(top==0)return false;top--;i++;continue;
        }
        int op=-2,prec=0;
        if(c=='+'){op=0;prec=1;} else if(c=='-'){op=1;prec=1;}
        else if(c=='*'){op=2;prec=2;} else if(c=='/'){op=3;prec=2;} else if(c=='%'){op=4;prec=2;} else if(c=='^'){op=5;prec=0;}
        if(op<0 || expect_value)return false;
        while(top>0 && operators[top-1]>=0 && (operators[top-1]>=2&&operators[top-1]<=4?2:operators[top-1]==5?0:1)>=prec) {
            post_kind[post_count]=1;post_value[post_count++]=operators[--top];
        }
        if(top>=255)return false;operators[top++]=op;i++;expect_value=true;
    }
    if(expect_value)return false;
    while(top>0) { if(operators[top-1]<0)return false;post_kind[post_count]=1;post_value[post_count++]=operators[--top]; }
    int kinds[256], values[256], sp=0;
    for(int p=0;p<post_count;p++) {
        if(post_kind[p]!=1) { kinds[sp]=post_kind[p];values[sp++]=post_value[p]; }
        else {
            if(sp<2 || count>=128)return false;
            int rk=kinds[--sp],rv=values[sp],lk=kinds[--sp],lv=values[sp];
            device int *row=records+count*8;
            row[0]=post_value[p];row[1]=lk;row[2]=lv;row[3]=rk;row[4]=rv;row[5]=count;row[6]=0;row[7]=0;
            kinds[sp]=1;values[sp++]=count;count++;
        }
    }
    if(sp!=1)return false;
    result_kind=kinds[0];result_value=values[0];return true;
}

// GPU C subset: int main(){ int local = expression; ... return expression; }
kernel void compile_return_expr(
    device const int *src [[buffer(0)]], constant int &length [[buffer(1)]],
    device int *records [[buffer(2)]], device int *meta [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    if(tid!=0)return;
    meta[0]=1;meta[1]=0;meta[2]=0;meta[3]=0;
    int main_at=-1, open=-1;
    for(int i=0;i+7<length;i++)
        if(src[i]=='i'&&src[i+1]=='n'&&src[i+2]=='t'&&src[i+3]==' '&&src[i+4]=='m'&&src[i+5]=='a'&&src[i+6]=='i'&&src[i+7]=='n'){main_at=i;break;}
    if(main_at<0)return;
    for(int i=main_at;i<length;i++)if(src[i]=='{'){open=i;break;}
    if(open<0)return;
    int names[128],lens[8],nlocals=0,count=0,i=open+1;
    while(true) {
        i=skip_space(src,length,i);
        if(i+1<length && src[i]=='i'&&src[i+1]=='f') {
            i=skip_space(src,length,i+2);if(i>=length||src[i]!='(')return;i++;i=skip_space(src,length,i);
            int ck=0,cv=0;
            if(!parse_expression(src,length,i,names,lens,nlocals,records,count,ck,cv))return;
            i=skip_space(src,length,i);if(i>=length||src[i]!=')')return;i++;i=skip_space(src,length,i);
            if(i+5>=length||src[i]!='r'||src[i+1]!='e'||src[i+2]!='t'||src[i+3]!='u'||src[i+4]!='r'||src[i+5]!='n')return;
            i=skip_space(src,length,i+6);int yes_kind=0,yes_value=0;int before=count;
            if(!parse_expression(src,length,i,names,lens,nlocals,records,count,yes_kind,yes_value)||count!=before)return;
            i=skip_space(src,length,i);if(i>=length||src[i]!=';')return;i++;i=skip_space(src,length,i);
            if(i+3>=length||src[i]!='e'||src[i+1]!='l'||src[i+2]!='s'||src[i+3]!='e')return;
            i=skip_space(src,length,i+4);if(i+5>=length||src[i]!='r'||src[i+1]!='e'||src[i+2]!='t'||src[i+3]!='u'||src[i+4]!='r'||src[i+5]!='n')return;
            i=skip_space(src,length,i+6);int no_kind=0,no_value=0;before=count;
            if(!parse_expression(src,length,i,names,lens,nlocals,records,count,no_kind,no_value)||count!=before)return;
            i=skip_space(src,length,i);if(i>=length||src[i]!=';')return;i++;i=skip_space(src,length,i);
            if(i>=length||src[i]!='}')return;i++;i=skip_space(src,length,i);if(i!=length||count>=128)return;
            device int *row=records+count*8;
            row[0]=7;row[1]=ck;row[2]=cv;row[3]=yes_kind;row[4]=yes_value;row[5]=count;row[6]=no_kind;row[7]=no_value;
            meta[0]=0;meta[1]=count+1;meta[2]=1;meta[3]=count;return;
        }
        if(i+5<length && src[i]=='r'&&src[i+1]=='e'&&src[i+2]=='t'&&src[i+3]=='u'&&src[i+4]=='r'&&src[i+5]=='n') {
            i+=6;i=skip_space(src,length,i);
            int kind=0,value=0;
            if(!parse_expression(src,length,i,names,lens,nlocals,records,count,kind,value))return;
            i=skip_space(src,length,i);if(i>=length||src[i]!=';')return;i++;
            i=skip_space(src,length,i);if(i>=length||src[i]!='}')return;i++;
            i=skip_space(src,length,i);if(i!=length)return;
            meta[0]=0;meta[1]=count;meta[2]=kind;meta[3]=value;return;
        }
        if(i+2>=length || src[i]!='i'||src[i+1]!='n'||src[i+2]!='t')return;
        i=skip_space(src,length,i+3);
        if(i>=length || nlocals>=8 || !is_alpha(src[i]))return;
        int start=i;
        while(i<length && (is_alpha(src[i])||is_digit(src[i])))i++;
        int nlen=i-start;if(nlen>16)return;
        for(int n=0;n<nlocals;n++) { bool same=lens[n]==nlen;for(int j=0;j<nlen;j++)same=same&&names[n*16+j]==src[start+j];if(same)return; }
        for(int j=0;j<nlen;j++)names[nlocals*16+j]=src[start+j];lens[nlocals]=nlen;
        i=skip_space(src,length,i);if(i>=length||src[i]!='=')return;i++;i=skip_space(src,length,i);
        int kind=0,value=0;
        if(!parse_expression(src,length,i,names,lens,nlocals,records,count,kind,value))return;
        i=skip_space(src,length,i);if(i>=length||src[i]!=';')return;i++;
        if(count>=128)return;
        device int *row=records+count*8;
        row[0]=6;row[1]=kind;row[2]=value;row[3]=0;row[4]=0;row[5]=nlocals;
        count++;nlocals++;
    }
}
