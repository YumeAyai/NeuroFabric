/* Headless compute context. Binding 0 = tasks, 1 = ASCII, 2 = resident registers. */
#define GL_GLEXT_PROTOTYPES
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/glcorearb.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static EGLDisplay display;
static EGLContext context;
static GLuint program;
static char message[8192];
const char *nf_info(void) { return message; }

int nf_open(const char *source, int simulation) {
    display=eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA,EGL_DEFAULT_DISPLAY,NULL);
    const EGLint attr[]={EGL_CONTEXT_MAJOR_VERSION,4,EGL_CONTEXT_MINOR_VERSION,3,
                          EGL_CONTEXT_OPENGL_PROFILE_MASK,EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,EGL_NONE};
    if (!eglInitialize(display,NULL,NULL) || !eglBindAPI(EGL_OPENGL_API) ||
        !(context=eglCreateContext(display,EGL_NO_CONFIG_KHR,EGL_NO_CONTEXT,attr)) ||
        !eglMakeCurrent(display,EGL_NO_SURFACE,EGL_NO_SURFACE,context)) {
        snprintf(message,sizeof message,"EGL context unavailable (0x%x)",eglGetError());
        return 1;
    }
    const char *name=(const char*)glGetString(GL_RENDERER);
    const char *driver=(const char*)glGetString(GL_VERSION);
    PFNEGLQUERYDISPLAYATTRIBEXTPROC getdev=(PFNEGLQUERYDISPLAYATTRIBEXTPROC)eglGetProcAddress("eglQueryDisplayAttribEXT");
    PFNEGLQUERYDEVICESTRINGEXTPROC devstr=(PFNEGLQUERYDEVICESTRINGEXTPROC)eglGetProcAddress("eglQueryDeviceStringEXT");
    EGLAttrib dev=0;
    const char *ext=NULL,*path=NULL;
    if (getdev && devstr && getdev(display,EGL_DEVICE_EXT,&dev)) {
        ext=devstr((EGLDeviceEXT)dev,EGL_EXTENSIONS);
        if (ext && strstr(ext,"EGL_EXT_device_drm_render_node"))
            path=devstr((EGLDeviceEXT)dev,EGL_DRM_RENDER_NODE_FILE_EXT);
    }
    int software=!name || !ext || strstr(ext,"EGL_MESA_device_software") ||
                 strstr(name,"llvmpipe") || strstr(name,"softpipe") || strstr(name,"SwiftShader");
    if (!simulation && (software || !path)) {
        snprintf(message,sizeof message,"No verified hardware render node (%s). GPU required.",name?name:"unknown");
        return 2;
    }
    if (simulation && !software) {
        snprintf(message,sizeof message,"Software mode requires LIBGL_ALWAYS_SOFTWARE=1");
        return 3;
    }
    snprintf(message,sizeof message,"%s | %s | %s",name,driver,path?path:"software");
    GLuint shader=glCreateShader(GL_COMPUTE_SHADER);
    glShaderSource(shader,1,&source,NULL);
    glCompileShader(shader);
    GLint ok;
    glGetShaderiv(shader,GL_COMPILE_STATUS,&ok);
    if (!ok) { glGetShaderInfoLog(shader,sizeof message,NULL,message); return 4; }
    program=glCreateProgram();
    glAttachShader(program,shader);
    glLinkProgram(program);
    glDeleteShader(shader);
    glGetProgramiv(program,GL_LINK_STATUS,&ok);
    if (!ok) { glGetProgramInfoLog(program,sizeof message,NULL,message); return 5; }
    glUseProgram(program);
    return 0;
}

int nf_dispatch(const uint32_t *jobs, unsigned n, const uint32_t *text, unsigned chars,
                const uint32_t *counts, unsigned levels, unsigned roots, int32_t *out) {
    unsigned width=0,total=0;
    for (unsigned l=0;l<levels;++l) {
        total+=counts[l];
        if(counts[l]>width) width=counts[l];
    }
    if(!n || total!=n || roots>n || n>65535) return -1;
    // Two 21-word records per value and 16 scratch records per live invocation.
    GLsizeiptr sizes[]={16L*n,4L*chars,84L*(2*n+16*width)};
    const void *src[]={jobs,text,NULL};
    GLint64 limit;
    glGetInteger64v(GL_MAX_SHADER_STORAGE_BLOCK_SIZE,&limit);
    if(sizes[2]>limit) return -2;
    GLuint b[3];
    glGenBuffers(3,b);
    for(int i=0;i<3;++i) {
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,b[i]);
        glBufferData(GL_SHADER_STORAGE_BUFFER,sizes[i],src[i],GL_DYNAMIC_DRAW);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,i,b[i]);
    }
    GLuint error=glGetError();
    unsigned offset=0;
    for(unsigned l=0;l<levels && !error;++l) {
        glUniform3i(0,offset,counts[l],2*n);
        glDispatchCompute((counts[l]+31)/32,1,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT|GL_BUFFER_UPDATE_BARRIER_BIT);
        error=glGetError();
        offset+=counts[l];
    }
    if(!error) {
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,b[2]);
        glGetBufferSubData(GL_SHADER_STORAGE_BUFFER,0,168L*roots,out);
        error=glGetError();
    }
    glDeleteBuffers(3,b);
    return error;
}

void nf_close(void) {
    if (program) glDeleteProgram(program);
    eglMakeCurrent(display,EGL_NO_SURFACE,EGL_NO_SURFACE,EGL_NO_CONTEXT);
    if(context) eglDestroyContext(display,context);
    eglTerminate(display);
    program=0;
    context=EGL_NO_CONTEXT;
}
