/* A second program in the existing Fabric context. Keep both programs and
   all buffers resident; the external C/RV fallback reuses the same context. */
#define GL_GLEXT_PROTOTYPES
#include <GL/glcorearb.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum { BATCH=16, SESSIONS=64, NBUF=5 };
static GLuint kernel, buffers[NBUF];
static GLint previous;
static int active;
static uint32_t ticket;

static void bind_all(void) {
    glUseProgram(kernel);
    for(int i=0;i<NBUF;i++) glBindBufferBase(GL_SHADER_STORAGE_BUFFER,i,buffers[i]);
}
static int finish(void) {
    glUseProgram(previous);
    return (int)glGetError();
}
void sp_close(void) {
    if(active) glDeleteBuffers(NBUF,buffers);
    if(kernel) glDeleteProgram(kernel);
    kernel=0;
    active=0;
}
int sp_open(const char *source, const int32_t *program, int words,
            const int32_t *classes, int vocab, const int32_t *off, char *msg) {
    glGetIntegerv(GL_CURRENT_PROGRAM,&previous);
    if(!previous || !glIsProgram(previous)) return -1;
    GLuint shader=glCreateShader(GL_COMPUTE_SHADER);
    glShaderSource(shader,1,&source,NULL);
    glCompileShader(shader);
    GLint ok;
    glGetShaderiv(shader,GL_COMPILE_STATUS,&ok);
    if(!ok) {
        glGetShaderInfoLog(shader,8192,NULL,msg);
        glDeleteShader(shader);
        return -2;
    }
    kernel=glCreateProgram();
    glAttachShader(kernel,shader);
    glLinkProgram(kernel);
    glDeleteShader(shader);
    glGetProgramiv(kernel,GL_LINK_STATUS,&ok);
    if(!ok) {
        glGetProgramInfoLog(kernel,8192,NULL,msg);
        return -3;
    }
    const void *src[]={program,classes,NULL,NULL,NULL};
    GLsizeiptr len[]={words*4L,vocab*4L,50*4*BATCH,51*8*BATCH,98*4*SESSIONS};
    glGenBuffers(NBUF,buffers);
    active=1;
    for(int i=0;i<NBUF;i++) {
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffers[i]);
        glBufferData(GL_SHADER_STORAGE_BUFFER,len[i],src[i],i<2?GL_STATIC_DRAW:GL_DYNAMIC_DRAW);
    }
    bind_all();
    glUniform4iv(1,1,off);
    return finish();
}
int sp_run(const int32_t *ids, float *out, int n, int slot, int fresh, int direct) {
    if(!active || slot<0 || slot>=SESSIONS || n<1 || n>BATCH) return -4;
    bind_all();
    glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffers[2]);
    glUniform1i(2,direct);
    // Every input row gets a sequence number. Every returned channel must
    // acknowledge that exact row before the caller can use any outputs.
    uint32_t src[BATCH][50], dst[BATCH][51][2];
    if(ticket>UINT32_MAX-BATCH) ticket=0;
    uint32_t first=ticket+1;
    ticket+=n;
    if(ids) {
        for(int i=0;i<n;i++){
            memcpy(src[i],ids+49*i,49*4);
            src[i][49]=first+i;
        }
        glBufferSubData(GL_SHADER_STORAGE_BUFFER,0,50*4*n,src);
    }
    for(int i=0;i<n;i++){
        glUniform4i(0,i,98*slot,fresh && !i,ids==NULL);
        glUniform1ui(3,first+i);
        glDispatchCompute(1,1,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    }
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffers[3]);
    glFinish();
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER,0,51*8*n,dst);
    int status=finish();
    if(status) return status;
    for(int i=0;i<n;i++) for(int j=0;j<51;j++){
        if(dst[i][j][1]!=first+(uint32_t)i){
            fprintf(stderr,"GPU stale result: row %d channel %d expected %u got %u\n",
                    i,j,first+i,dst[i][j][1]);
            return -5;
        }
        memcpy(out+51*i+j,&dst[i][j][0],4);
    }
    return 0;
}
