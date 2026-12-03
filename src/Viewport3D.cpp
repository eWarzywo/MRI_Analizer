#include "Viewport3D.hpp"
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <cmath>
#include <cstddef>
#include <algorithm>
#include <stdexcept>
#include <string>

// Minimalny, samodzielny zestaw typów, stałych i wskaźników funkcji OpenGL 3.3 Core
// ładowanych bezpośrednio przez glfwGetProcAddress (zero konfliktów nagłówków)
namespace gl33 {

using GLenum     = unsigned int;
using GLboolean  = unsigned char;
using GLbitfield = unsigned int;
using GLint      = int;
using GLsizei    = int;
using GLuint     = unsigned int;
using GLfloat    = float;
using GLchar     = char;
using GLsizeiptr = std::ptrdiff_t;

constexpr GLenum GL_DEPTH_BUFFER_BIT         = 0x00000100;
constexpr GLenum GL_COLOR_BUFFER_BIT         = 0x00004000;
constexpr GLenum GL_FALSE                    = 0;
constexpr GLenum GL_TRIANGLES                = 0x0004;
constexpr GLenum GL_DEPTH_TEST               = 0x0B71;
constexpr GLenum GL_BLEND                    = 0x0BE2;
constexpr GLenum GL_SRC_ALPHA                = 0x0302;
constexpr GLenum GL_ONE_MINUS_SRC_ALPHA      = 0x0303;
constexpr GLenum GL_TEXTURE_2D               = 0x0DE1;
constexpr GLenum GL_UNSIGNED_BYTE            = 0x1401;
constexpr GLenum GL_FLOAT                    = 0x1406;
constexpr GLenum GL_RGBA                     = 0x1908;
constexpr GLenum GL_RGBA8                    = 0x8058;
constexpr GLenum GL_TEXTURE_MAG_FILTER       = 0x2800;
constexpr GLenum GL_TEXTURE_MIN_FILTER       = 0x2801;
constexpr GLenum GL_LINEAR                   = 0x2601;
constexpr GLenum GL_ARRAY_BUFFER             = 0x8892;
constexpr GLenum GL_STATIC_DRAW              = 0x88E4;
constexpr GLenum GL_FRAGMENT_SHADER          = 0x8B30;
constexpr GLenum GL_VERTEX_SHADER            = 0x8B31;
constexpr GLenum GL_COMPILE_STATUS           = 0x8B81;
constexpr GLenum GL_FRAMEBUFFER              = 0x8D40;
constexpr GLenum GL_RENDERBUFFER             = 0x8D41;
constexpr GLenum GL_DEPTH24_STENCIL8         = 0x88F0;
constexpr GLenum GL_COLOR_ATTACHMENT0        = 0x8CE0;
constexpr GLenum GL_DEPTH_STENCIL_ATTACHMENT = 0x821A;
constexpr GLenum GL_FRAMEBUFFER_BINDING      = 0x8CA6;
constexpr GLenum GL_VIEWPORT                 = 0x0BA2;

#ifndef APIENTRY
#ifdef _WIN32
#define APIENTRY __stdcall
#else
#define APIENTRY
#endif
#endif

struct Procs {
    void (APIENTRY *ClearColor)(GLfloat, GLfloat, GLfloat, GLfloat) = nullptr;
    void (APIENTRY *Clear)(GLbitfield) = nullptr;
    void (APIENTRY *Enable)(GLenum) = nullptr;
    void (APIENTRY *Disable)(GLenum) = nullptr;
    void (APIENTRY *BlendFunc)(GLenum, GLenum) = nullptr;
    void (APIENTRY *DepthMask)(GLboolean) = nullptr;
    void (APIENTRY *Viewport)(GLint, GLint, GLsizei, GLsizei) = nullptr;
    void (APIENTRY *GetIntegerv)(GLenum, GLint*) = nullptr;

    void (APIENTRY *GenTextures)(GLsizei, GLuint*) = nullptr;
    void (APIENTRY *DeleteTextures)(GLsizei, const GLuint*) = nullptr;
    void (APIENTRY *BindTexture)(GLenum, GLuint) = nullptr;
    void (APIENTRY *TexImage2D)(GLenum, GLint, GLint, GLsizei, GLsizei, GLint, GLenum, GLenum, const void*) = nullptr;
    void (APIENTRY *TexParameteri)(GLenum, GLenum, GLint) = nullptr;

    void (APIENTRY *GenFramebuffers)(GLsizei, GLuint*) = nullptr;
    void (APIENTRY *DeleteFramebuffers)(GLsizei, const GLuint*) = nullptr;
    void (APIENTRY *BindFramebuffer)(GLenum, GLuint) = nullptr;
    void (APIENTRY *FramebufferTexture2D)(GLenum, GLenum, GLenum, GLuint, GLint) = nullptr;
    void (APIENTRY *FramebufferRenderbuffer)(GLenum, GLenum, GLenum, GLuint) = nullptr;

    void (APIENTRY *GenRenderbuffers)(GLsizei, GLuint*) = nullptr;
    void (APIENTRY *DeleteRenderbuffers)(GLsizei, const GLuint*) = nullptr;
    void (APIENTRY *BindRenderbuffer)(GLenum, GLuint) = nullptr;
    void (APIENTRY *RenderbufferStorage)(GLenum, GLenum, GLsizei, GLsizei) = nullptr;

    void (APIENTRY *GenVertexArrays)(GLsizei, GLuint*) = nullptr;
    void (APIENTRY *DeleteVertexArrays)(GLsizei, const GLuint*) = nullptr;
    void (APIENTRY *BindVertexArray)(GLuint) = nullptr;

    void (APIENTRY *GenBuffers)(GLsizei, GLuint*) = nullptr;
    void (APIENTRY *DeleteBuffers)(GLsizei, const GLuint*) = nullptr;
    void (APIENTRY *BindBuffer)(GLenum, GLuint) = nullptr;
    void (APIENTRY *BufferData)(GLenum, GLsizeiptr, const void*, GLenum) = nullptr;
    void (APIENTRY *VertexAttribPointer)(GLuint, GLint, GLenum, GLboolean, GLsizei, const void*) = nullptr;
    void (APIENTRY *EnableVertexAttribArray)(GLuint) = nullptr;
    void (APIENTRY *DrawArrays)(GLenum, GLint, GLsizei) = nullptr;

    GLuint (APIENTRY *CreateShader)(GLenum) = nullptr;
    void (APIENTRY *DeleteShader)(GLuint) = nullptr;
    void (APIENTRY *ShaderSource)(GLuint, GLsizei, const GLchar* const*, const GLint*) = nullptr;
    void (APIENTRY *CompileShader)(GLuint) = nullptr;
    void (APIENTRY *GetShaderiv)(GLuint, GLenum, GLint*) = nullptr;
    void (APIENTRY *GetShaderInfoLog)(GLuint, GLsizei, GLsizei*, GLchar*) = nullptr;

    GLuint (APIENTRY *CreateProgram)() = nullptr;
    void (APIENTRY *DeleteProgram)(GLuint) = nullptr;
    void (APIENTRY *AttachShader)(GLuint, GLuint) = nullptr;
    void (APIENTRY *LinkProgram)(GLuint) = nullptr;
    void (APIENTRY *UseProgram)(GLuint) = nullptr;
    GLint (APIENTRY *GetUniformLocation)(GLuint, const GLchar*) = nullptr;
    void (APIENTRY *Uniform1f)(GLint, GLfloat) = nullptr;
    void (APIENTRY *Uniform3f)(GLint, GLfloat, GLfloat, GLfloat) = nullptr;
    void (APIENTRY *UniformMatrix4fv)(GLint, GLsizei, GLboolean, const GLfloat*) = nullptr;

    bool loaded = false;
};

Procs& fn() {
    static Procs p;
    if (!p.loaded) {
        auto load = [](auto& ptr, const char* name) {
            ptr = reinterpret_cast<std::remove_reference_t<decltype(ptr)>>(glfwGetProcAddress(name));
        };
        load(p.ClearColor, "glClearColor");
        load(p.Clear, "glClear");
        load(p.Enable, "glEnable");
        load(p.Disable, "glDisable");
        load(p.BlendFunc, "glBlendFunc");
        load(p.DepthMask, "glDepthMask");
        load(p.Viewport, "glViewport");
        load(p.GetIntegerv, "glGetIntegerv");

        load(p.GenTextures, "glGenTextures");
        load(p.DeleteTextures, "glDeleteTextures");
        load(p.BindTexture, "glBindTexture");
        load(p.TexImage2D, "glTexImage2D");
        load(p.TexParameteri, "glTexParameteri");

        load(p.GenFramebuffers, "glGenFramebuffers");
        load(p.DeleteFramebuffers, "glDeleteFramebuffers");
        load(p.BindFramebuffer, "glBindFramebuffer");
        load(p.FramebufferTexture2D, "glFramebufferTexture2D");
        load(p.FramebufferRenderbuffer, "glFramebufferRenderbuffer");

        load(p.GenRenderbuffers, "glGenRenderbuffers");
        load(p.DeleteRenderbuffers, "glDeleteRenderbuffers");
        load(p.BindRenderbuffer, "glBindRenderbuffer");
        load(p.RenderbufferStorage, "glRenderbufferStorage");

        load(p.GenVertexArrays, "glGenVertexArrays");
        load(p.DeleteVertexArrays, "glDeleteVertexArrays");
        load(p.BindVertexArray, "glBindVertexArray");

        load(p.GenBuffers, "glGenBuffers");
        load(p.DeleteBuffers, "glDeleteBuffers");
        load(p.BindBuffer, "glBindBuffer");
        load(p.BufferData, "glBufferData");
        load(p.VertexAttribPointer, "glVertexAttribPointer");
        load(p.EnableVertexAttribArray, "glEnableVertexAttribArray");
        load(p.DrawArrays, "glDrawArrays");

        load(p.CreateShader, "glCreateShader");
        load(p.DeleteShader, "glDeleteShader");
        load(p.ShaderSource, "glShaderSource");
        load(p.CompileShader, "glCompileShader");
        load(p.GetShaderiv, "glGetShaderiv");
        load(p.GetShaderInfoLog, "glGetShaderInfoLog");

        load(p.CreateProgram, "glCreateProgram");
        load(p.DeleteProgram, "glDeleteProgram");
        load(p.AttachShader, "glAttachShader");
        load(p.LinkProgram, "glLinkProgram");
        load(p.UseProgram, "glUseProgram");
        load(p.GetUniformLocation, "glGetUniformLocation");
        load(p.Uniform1f, "glUniform1f");
        load(p.Uniform3f, "glUniform3f");
        load(p.UniformMatrix4fv, "glUniformMatrix4fv");
        p.loaded = true;
    }
    return p;
}

} // namespace gl33

namespace {

constexpr const char* kVertexShaderSrc = R"(
#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aNormal;
layout (location = 2) in vec4 aColor;

uniform mat4 uMVP;
uniform mat4 uModel;

out vec3 vNormal;
out vec3 vFragPos;
out vec4 vColor;

void main() {
    vec4 worldPos = uModel * vec4(aPos, 1.0);
    vFragPos = worldPos.xyz;
    vNormal = mat3(uModel) * aNormal;
    vColor = aColor;
    gl_Position = uMVP * vec4(aPos, 1.0);
}
)";

constexpr const char* kFragmentShaderSrc = R"(
#version 330 core
in vec3 vNormal;
in vec3 vFragPos;
in vec4 vColor;

uniform vec3 uViewPos;
uniform float uAlphaScale;

out vec4 FragColor;

void main() {
    vec3 N = normalize(vNormal);
    if (!gl_FrontFacing) N = -N;

    vec3 V = normalize(uViewPos - vFragPos);
    vec3 L1 = normalize(vec3(0.7, 0.9, 0.8));
    vec3 L2 = normalize(vec3(-0.8, -0.4, -0.5));

    float diff1 = max(dot(N, L1), 0.0);
    float diff2 = max(dot(N, L2), 0.0) * 0.35;

    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 2.2);

    vec3 H = normalize(L1 + V);
    float spec = pow(max(dot(N, H), 0.0), 24.0) * 0.25;

    vec3 lit = vColor.rgb * (0.28 + 0.65 * diff1 + diff2) + vec3(spec) + vColor.rgb * fresnel * 0.35;
    float finalAlpha = clamp(vColor.a * uAlphaScale * (0.75 + 0.55 * fresnel), 0.0, 1.0);
    FragColor = vec4(lit, finalAlpha);
}
)";

using Mat4 = std::array<float, 16>;

Mat4 multiplyMat4(const Mat4& a, const Mat4& b) {
    Mat4 res{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                sum += a[k * 4 + row] * b[col * 4 + k];
            }
            res[col * 4 + row] = sum;
        }
    }
    return res;
}

Mat4 perspectiveMat4(float fovRad, float aspect, float zNear, float zFar) {
    Mat4 m{};
    const float f = 1.0f / std::tan(fovRad * 0.5f);
    m[0] = f / aspect;
    m[5] = f;
    m[10] = (zFar + zNear) / (zNear - zFar);
    m[11] = -1.0f;
    m[14] = (2.0f * zFar * zNear) / (zNear - zFar);
    return m;
}

Mat4 lookAtMat4(const std::array<float, 3>& eye, const std::array<float, 3>& center, const std::array<float, 3>& up) {
    auto sub = [](const std::array<float, 3>& a, const std::array<float, 3>& b) {
        return std::array<float, 3>{a[0] - b[0], a[1] - b[1], a[2] - b[2]};
    };
    auto norm = [](const std::array<float, 3>& v) {
        float l = std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]) + 1e-8f;
        return std::array<float, 3>{v[0]/l, v[1]/l, v[2]/l};
    };
    auto cross = [](const std::array<float, 3>& a, const std::array<float, 3>& b) {
        return std::array<float, 3>{
            a[1]*b[2] - a[2]*b[1],
            a[2]*b[0] - a[0]*b[2],
            a[0]*b[1] - a[1]*b[0]
        };
    };

    const auto f = norm(sub(center, eye));
    const auto s = norm(cross(f, up));
    const auto u = cross(s, f);

    Mat4 m{};
    m[0] = s[0];  m[4] = s[1];  m[8]  = s[2];  m[12] = -(s[0]*eye[0] + s[1]*eye[1] + s[2]*eye[2]);
    m[1] = u[0];  m[5] = u[1];  m[9]  = u[2];  m[13] = -(u[0]*eye[0] + u[1]*eye[1] + u[2]*eye[2]);
    m[2] = -f[0]; m[6] = -f[1]; m[10] = -f[2]; m[14] =  (f[0]*eye[0] + f[1]*eye[1] + f[2]*eye[2]);
    m[15] = 1.0f;
    return m;
}

gl33::GLuint compileShader(gl33::GLenum type, const char* src) {
    auto& gl = gl33::fn();
    gl33::GLuint shader = gl.CreateShader(type);
    gl.ShaderSource(shader, 1, &src, nullptr);
    gl.CompileShader(shader);
    gl33::GLint ok = 0;
    gl.GetShaderiv(shader, gl33::GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[512];
        gl.GetShaderInfoLog(shader, sizeof(log), nullptr, log);
        gl.DeleteShader(shader);
        throw std::runtime_error(std::string("Błąd kompilacji shadera 3D: ") + log);
    }
    return shader;
}

} // namespace

Viewport3D::Viewport3D(int width, int height) : width_(width), height_(height) {
    initGL();
}

Viewport3D::~Viewport3D() {
    auto& gl = gl33::fn();
    if (brainVbo_) gl.DeleteBuffers(1, &brainVbo_);
    if (brainVao_) gl.DeleteVertexArrays(1, &brainVao_);
    if (tumorVbo_) gl.DeleteBuffers(1, &tumorVbo_);
    if (tumorVao_) gl.DeleteVertexArrays(1, &tumorVao_);
    if (gtVbo_) gl.DeleteBuffers(1, &gtVbo_);
    if (gtVao_) gl.DeleteVertexArrays(1, &gtVao_);
    if (shaderProgram_) gl.DeleteProgram(shaderProgram_);
    if (depthRbo_) gl.DeleteRenderbuffers(1, &depthRbo_);
    if (colorTex_) gl.DeleteTextures(1, &colorTex_);
    if (fbo_) gl.DeleteFramebuffers(1, &fbo_);
}

void Viewport3D::initGL() {
    auto& gl = gl33::fn();

    gl33::GLuint vs = compileShader(gl33::GL_VERTEX_SHADER, kVertexShaderSrc);
    gl33::GLuint fs = compileShader(gl33::GL_FRAGMENT_SHADER, kFragmentShaderSrc);
    shaderProgram_ = gl.CreateProgram();
    gl.AttachShader(shaderProgram_, vs);
    gl.AttachShader(shaderProgram_, fs);
    gl.LinkProgram(shaderProgram_);
    gl.DeleteShader(vs);
    gl.DeleteShader(fs);

    gl.GenFramebuffers(1, &fbo_);
    gl.BindFramebuffer(gl33::GL_FRAMEBUFFER, fbo_);

    gl.GenTextures(1, &colorTex_);
    gl.BindTexture(gl33::GL_TEXTURE_2D, colorTex_);
    gl.TexImage2D(gl33::GL_TEXTURE_2D, 0, gl33::GL_RGBA8, width_, height_, 0, gl33::GL_RGBA, gl33::GL_UNSIGNED_BYTE, nullptr);
    gl.TexParameteri(gl33::GL_TEXTURE_2D, gl33::GL_TEXTURE_MIN_FILTER, gl33::GL_LINEAR);
    gl.TexParameteri(gl33::GL_TEXTURE_2D, gl33::GL_TEXTURE_MAG_FILTER, gl33::GL_LINEAR);
    gl.FramebufferTexture2D(gl33::GL_FRAMEBUFFER, gl33::GL_COLOR_ATTACHMENT0, gl33::GL_TEXTURE_2D, colorTex_, 0);

    gl.GenRenderbuffers(1, &depthRbo_);
    gl.BindRenderbuffer(gl33::GL_RENDERBUFFER, depthRbo_);
    gl.RenderbufferStorage(gl33::GL_RENDERBUFFER, gl33::GL_DEPTH24_STENCIL8, width_, height_);
    gl.FramebufferRenderbuffer(gl33::GL_FRAMEBUFFER, gl33::GL_DEPTH_STENCIL_ATTACHMENT, gl33::GL_RENDERBUFFER, depthRbo_);

    gl.BindFramebuffer(gl33::GL_FRAMEBUFFER, 0);

    auto setupVaoVbo = [&gl](unsigned int& vao, unsigned int& vbo) {
        gl.GenVertexArrays(1, &vao);
        gl.GenBuffers(1, &vbo);
        gl.BindVertexArray(vao);
        gl.BindBuffer(gl33::GL_ARRAY_BUFFER, vbo);
        gl.VertexAttribPointer(0, 3, gl33::GL_FLOAT, gl33::GL_FALSE, sizeof(Vertex3D), reinterpret_cast<void*>(offsetof(Vertex3D, px)));
        gl.EnableVertexAttribArray(0);
        gl.VertexAttribPointer(1, 3, gl33::GL_FLOAT, gl33::GL_FALSE, sizeof(Vertex3D), reinterpret_cast<void*>(offsetof(Vertex3D, nx)));
        gl.EnableVertexAttribArray(1);
        gl.VertexAttribPointer(2, 4, gl33::GL_FLOAT, gl33::GL_FALSE, sizeof(Vertex3D), reinterpret_cast<void*>(offsetof(Vertex3D, r)));
        gl.EnableVertexAttribArray(2);
        gl.BindVertexArray(0);
    };

    setupVaoVbo(brainVao_, brainVbo_);
    setupVaoVbo(tumorVao_, tumorVbo_);
    setupVaoVbo(gtVao_, gtVbo_);
}

void Viewport3D::extractSurfaceMesh(
    const Volume3D& vol,
    float threshold,
    int step,
    float r, float g, float b, float a,
    std::vector<Vertex3D>& outVerts,
    const Volume3D* excludeMask
) {
    const int w = static_cast<int>(vol.width());
    const int h = static_cast<int>(vol.height());
    const int d = static_cast<int>(vol.depth());
    const auto sp = vol.spacing();

    const float physW = static_cast<float>(w) * sp[0];
    const float physH = static_cast<float>(h) * sp[1];
    const float physD = static_cast<float>(d) * sp[2];
    const float maxDim = std::max({physW, physH, physD, 1.0f});

    auto isOccupied = [&](int x, int y, int z) -> bool {
        if (x < 0 || x >= w || y < 0 || y >= h || z < 0 || z >= d) return false;
        if (excludeMask && excludeMask->at(x, y, z) > 0.5f) return false;
        return vol.at(x, y, z) > threshold;
    };

    auto toWorld = [&](float vx, float vy, float vz) -> std::array<float, 3> {
        float wx = ((vx * sp[0]) - physW * 0.5f) / maxDim * 1.65f;
        float wy = ((vz * sp[2]) - physD * 0.5f) / maxDim * 1.65f;
        float wz = ((vy * sp[1]) - physH * 0.5f) / maxDim * 1.65f;
        return {wx, wy, wz};
    };

    const int dirs[6][3] = {
        { 1,  0,  0}, {-1,  0,  0},
        { 0,  1,  0}, { 0, -1,  0},
        { 0,  0,  1}, { 0,  0, -1}
    };

    const float faceOffsets[6][4][3] = {
        {{1,0,0}, {1,1,0}, {1,1,1}, {1,0,1}},
        {{0,0,1}, {0,1,1}, {0,1,0}, {0,0,0}},
        {{0,1,1}, {1,1,1}, {1,1,0}, {0,1,0}},
        {{0,0,0}, {1,0,0}, {1,0,1}, {0,0,1}},
        {{0,0,1}, {1,0,1}, {1,1,1}, {0,1,1}},
        {{0,1,0}, {1,1,0}, {1,0,0}, {0,0,0}}
    };

    const float s = static_cast<float>(step);

    for (int z = 0; z < d; z += step) {
        for (int y = 0; y < h; y += step) {
            for (int x = 0; x < w; x += step) {
                if (!isOccupied(x, y, z)) continue;

                for (int f = 0; f < 6; ++f) {
                    int nx = x + dirs[f][0] * step;
                    int ny = y + dirs[f][1] * step;
                    int nz = z + dirs[f][2] * step;

                    if (!isOccupied(nx, ny, nz)) {
                        float gx = static_cast<float>(isOccupied(x - step, y, z)) - static_cast<float>(isOccupied(x + step, y, z));
                        float gy = static_cast<float>(isOccupied(x, y - step, z)) - static_cast<float>(isOccupied(x, y + step, z));
                        float gz = static_cast<float>(isOccupied(x, y, z - step)) - static_cast<float>(isOccupied(x, y, z + step));

                        float nrmX = gx + static_cast<float>(dirs[f][0]) * 1.4f;
                        float nrmY = gz + static_cast<float>(dirs[f][2]) * 1.4f;
                        float nrmZ = gy + static_cast<float>(dirs[f][1]) * 1.4f;
                        float len = std::sqrt(nrmX*nrmX + nrmY*nrmY + nrmZ*nrmZ) + 1e-6f;
                        nrmX /= len; nrmY /= len; nrmZ /= len;

                        std::array<float, 3> p[4];
                        for (int k = 0; k < 4; ++k) {
                            p[k] = toWorld(
                                static_cast<float>(x) + faceOffsets[f][k][0] * s,
                                static_cast<float>(y) + faceOffsets[f][k][1] * s,
                                static_cast<float>(z) + faceOffsets[f][k][2] * s
                            );
                        }

                        const int triIdx[6] = {0, 1, 2, 0, 2, 3};
                        for (int idx : triIdx) {
                            outVerts.push_back(Vertex3D{
                                p[idx][0], p[idx][1], p[idx][2],
                                nrmX, nrmY, nrmZ,
                                r, g, b, a
                            });
                        }
                    }
                }
            }
        }
    }
}

void Viewport3D::buildBrainMesh(const Volume3D& brainVol) {
    auto& gl = gl33::fn();
    brainVertices_.clear();
    extractSurfaceMesh(brainVol, 1e-3f, 3, 0.72f, 0.78f, 0.88f, 1.0f, brainVertices_);

    gl.BindBuffer(gl33::GL_ARRAY_BUFFER, brainVbo_);
    gl.BufferData(gl33::GL_ARRAY_BUFFER, static_cast<gl33::GLsizeiptr>(brainVertices_.size() * sizeof(Vertex3D)), brainVertices_.data(), gl33::GL_STATIC_DRAW);
    gl.BindBuffer(gl33::GL_ARRAY_BUFFER, 0);
}

void Viewport3D::buildTumorMeshes(const std::array<Volume3D, 3>& predMasks, const Volume3D* gtMask) {
    auto& gl = gl33::fn();
    tumorVertices_.clear();

    extractSurfaceMesh(predMasks[0], 0.5f, 1, 1.00f, 0.22f, 0.22f, 1.00f, tumorVertices_);
    extractSurfaceMesh(predMasks[1], 0.5f, 2, 1.00f, 0.65f, 0.12f, 0.58f, tumorVertices_, &predMasks[0]);
    extractSurfaceMesh(predMasks[2], 0.5f, 2, 0.20f, 0.68f, 1.00f, 0.34f, tumorVertices_, &predMasks[1]);

    gl.BindBuffer(gl33::GL_ARRAY_BUFFER, tumorVbo_);
    gl.BufferData(gl33::GL_ARRAY_BUFFER, static_cast<gl33::GLsizeiptr>(tumorVertices_.size() * sizeof(Vertex3D)), tumorVertices_.data(), gl33::GL_STATIC_DRAW);

    gtVertices_.clear();
    if (gtMask) {
        extractSurfaceMesh(*gtMask, 0.5f, 2, 0.20f, 0.95f, 0.45f, 0.55f, gtVertices_);
        gl.BindBuffer(gl33::GL_ARRAY_BUFFER, gtVbo_);
        gl.BufferData(gl33::GL_ARRAY_BUFFER, static_cast<gl33::GLsizeiptr>(gtVertices_.size() * sizeof(Vertex3D)), gtVertices_.data(), gl33::GL_STATIC_DRAW);
    }

    gl.BindBuffer(gl33::GL_ARRAY_BUFFER, 0);
}

void Viewport3D::onMouseDrag(float dx, float dy) {
    yawDeg_ -= dx * 0.45f;
    pitchDeg_ = std::clamp(pitchDeg_ + dy * 0.45f, -85.0f, 85.0f);
}

void Viewport3D::onMouseScroll(float wheelDelta) {
    distance_ = std::clamp(distance_ - wheelDelta * 0.18f, 0.85f, 5.0f);
}

void Viewport3D::resetCamera() {
    yawDeg_ = 38.0f;
    pitchDeg_ = 22.0f;
    distance_ = 2.35f;
}

void Viewport3D::render(
    float brainAlpha,
    float tumorAlpha,
    bool showPred,
    bool showGt,
    bool autoRotate,
    float deltaTime
) {
    auto& gl = gl33::fn();

    if (autoRotate) {
        yawDeg_ += 22.0f * deltaTime;
        if (yawDeg_ > 360.0f) yawDeg_ -= 360.0f;
    }

    gl33::GLint prevFbo = 0;
    gl33::GLint prevViewport[4] = {0, 0, 0, 0};
    gl.GetIntegerv(gl33::GL_FRAMEBUFFER_BINDING, &prevFbo);
    gl.GetIntegerv(gl33::GL_VIEWPORT, prevViewport);

    gl.BindFramebuffer(gl33::GL_FRAMEBUFFER, fbo_);
    gl.Viewport(0, 0, width_, height_);
    gl.ClearColor(0.06f, 0.07f, 0.09f, 1.0f);
    gl.Clear(gl33::GL_COLOR_BUFFER_BIT | gl33::GL_DEPTH_BUFFER_BIT);

    gl.Enable(gl33::GL_DEPTH_TEST);
    gl.Enable(gl33::GL_BLEND);
    gl.BlendFunc(gl33::GL_SRC_ALPHA, gl33::GL_ONE_MINUS_SRC_ALPHA);

    const float yawRad = yawDeg_ * 3.14159265f / 180.0f;
    const float pitchRad = pitchDeg_ * 3.14159265f / 180.0f;

    const std::array<float, 3> eye = {
        distance_ * std::cos(pitchRad) * std::sin(yawRad),
        distance_ * std::sin(pitchRad),
        distance_ * std::cos(pitchRad) * std::cos(yawRad)
    };

    Mat4 model{};
    model[0] = model[5] = model[10] = model[15] = 1.0f;
    Mat4 view = lookAtMat4(eye, {0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f});
    Mat4 proj = perspectiveMat4(45.0f * 3.14159265f / 180.0f, static_cast<float>(width_) / static_cast<float>(height_), 0.1f, 20.0f);
    Mat4 mvp = multiplyMat4(proj, multiplyMat4(view, model));

    gl.UseProgram(shaderProgram_);
    gl.UniformMatrix4fv(gl.GetUniformLocation(shaderProgram_, "uMVP"), 1, gl33::GL_FALSE, mvp.data());
    gl.UniformMatrix4fv(gl.GetUniformLocation(shaderProgram_, "uModel"), 1, gl33::GL_FALSE, model.data());
    gl.Uniform3f(gl.GetUniformLocation(shaderProgram_, "uViewPos"), eye[0], eye[1], eye[2]);

    if (showPred && !tumorVertices_.empty()) {
        gl.DepthMask(1);
        gl.Uniform1f(gl.GetUniformLocation(shaderProgram_, "uAlphaScale"), tumorAlpha);
        gl.BindVertexArray(tumorVao_);
        gl.DrawArrays(gl33::GL_TRIANGLES, 0, static_cast<gl33::GLsizei>(tumorVertices_.size()));
    }

    if (showGt && !gtVertices_.empty()) {
        gl.DepthMask(1);
        gl.Uniform1f(gl.GetUniformLocation(shaderProgram_, "uAlphaScale"), 0.85f);
        gl.BindVertexArray(gtVao_);
        gl.DrawArrays(gl33::GL_TRIANGLES, 0, static_cast<gl33::GLsizei>(gtVertices_.size()));
    }

    if (!brainVertices_.empty() && brainAlpha > 0.01f) {
        gl.DepthMask(0);
        gl.Uniform1f(gl.GetUniformLocation(shaderProgram_, "uAlphaScale"), brainAlpha);
        gl.BindVertexArray(brainVao_);
        gl.DrawArrays(gl33::GL_TRIANGLES, 0, static_cast<gl33::GLsizei>(brainVertices_.size()));
        gl.DepthMask(1);
    }

    gl.BindVertexArray(0);
    gl.UseProgram(0);
    gl.Disable(gl33::GL_BLEND);
    gl.Disable(gl33::GL_DEPTH_TEST);

    gl.BindFramebuffer(gl33::GL_FRAMEBUFFER, static_cast<gl33::GLuint>(prevFbo));
    gl.Viewport(prevViewport[0], prevViewport[1], prevViewport[2], prevViewport[3]);
}