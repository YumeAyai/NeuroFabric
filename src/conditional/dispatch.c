// Uses the EGL context and program created by ../gpu/device.c.
#define GL_GLEXT_PROTOTYPES
#include <GL/glcorearb.h>
#include <stdint.h>
static GLuint buffers[3];

int conditional_init(void) {
    // Header and 64 SSA instructions, eight versioned slots, response.
    const int sizes[] = {4*(4+64*4), 4*8*7, 4*9};
    uint32_t zero[8*7]={0};
    glGenBuffers(3,buffers);
    for (int i=0;i<3;++i) {
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffers[i]);
        glBufferData(GL_SHADER_STORAGE_BUFFER,sizes[i],i==1?zero:0,GL_DYNAMIC_DRAW);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,i,buffers[i]);
    }
    return glGetError();
}

int conditional_run(const uint32_t *data, unsigned n, uint32_t *out, unsigned words) {
    if (!n || n>256 || !data[1] || data[1]>64 || (words!=3 && words!=9)) return -1;
    glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffers[0]);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER,0,4*(4+n),data);
    glDispatchCompute(1,1,1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT|GL_BUFFER_UPDATE_BARRIER_BIT);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffers[2]);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER,0,4*words,out);
    return glGetError();
}

void conditional_free(void) { glDeleteBuffers(3,buffers); }
