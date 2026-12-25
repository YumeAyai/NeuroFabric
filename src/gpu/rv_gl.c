/* Loaded alongside device.c. Keep the current GL program for C/RV fallback. */
#define GL_GLEXT_PROTOTYPES
#include <GL/glcorearb.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static GLuint kernel, buf[2];
static unsigned ticket;

int rv_init(const char *src,char *msg) {
    if(kernel) return 0;
    GLuint shader=glCreateShader(GL_COMPUTE_SHADER);
    glShaderSource(shader,1,&src,NULL);
    glCompileShader(shader);
    GLint ok;
    glGetShaderiv(shader,GL_COMPILE_STATUS,&ok);
    if(!ok) {
        glGetShaderInfoLog(shader,8192,NULL,msg);
        glDeleteShader(shader);
        return -1;
    }
    kernel=glCreateProgram();
    glAttachShader(kernel,shader);
    glLinkProgram(kernel);
    glDeleteShader(shader);
    glGetProgramiv(kernel,GL_LINK_STATUS,&ok);
    if(!ok) {
        glGetProgramInfoLog(kernel,8192,NULL,msg);
        glDeleteProgram(kernel); kernel=0;
        return -2;
    }
    glGenBuffers(2,buf);
    return glGetError();
}

int rv_upload(const uint32_t *code, unsigned words) {
    if(!kernel || !words) return -3;
    glBindBuffer(GL_SHADER_STORAGE_BUFFER,buf[0]);
    glBufferData(GL_SHADER_STORAGE_BUFFER,words*4L,code,GL_STATIC_DRAW);
    return glGetError();
}

/* 16 control words, 32 registers, 8192 RAM words, 256 putchar slots,
   optional 68 words per scalar boundary or 104 for loop-capable logs. One submission per bounded burst. */
int rv_exec(uint32_t *state, unsigned words, unsigned limit, int audit) {
    if(!kernel || limit<1 || limit>4096 ||
       words!=16+32+8192+256+(audit==2?104*limit:(audit?68*limit:0))) return -4;
    GLint prev;
    glGetIntegerv(GL_CURRENT_PROGRAM,&prev);
    glUseProgram(kernel);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER,buf[1]);
    if(!++ticket) ++ticket;
    state[15]=0;
    glBufferData(GL_SHADER_STORAGE_BUFFER,words*4L,state,GL_STREAM_READ);
    for(int j=0;j<2;j++) glBindBufferBase(GL_SHADER_STORAGE_BUFFER,j,buf[j]);
    glUniform3ui(0,limit,audit,ticket);
    glDispatchCompute(1,1,1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT|GL_SHADER_STORAGE_BARRIER_BIT);
    glFinish();
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER,0,words*4L,state);
    glUseProgram(prev);
    int error=glGetError();
    if(error) return error;
    return state[15]==ticket ? 0 : -5;
}
