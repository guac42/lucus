#ifndef LUCUS_PERSPECTIVECAMERA_H
#define LUCUS_PERSPECTIVECAMERA_H

#include <glm/gtc/matrix_transform.hpp>

#include "Camera.hpp"

class PerspectiveCamera : public Camera {
public:
    explicit PerspectiveCamera(float aspectRatio = 1.0f, float fovy = 45.0f, float nearPlane = 0.001f, float farPlane = 1000.0f);

    ~PerspectiveCamera() override = default;

    void setAspectRatio(float aspectRatio);

    float getVerticalFOV() const;
    void setVerticalFOV(float fovy);

    void setNearClipPlane(float near);

    void setFarClipPlane(float far);

protected:
    void mUpdateProjectionMatrix();

private:
    float _aspectRatio;
    float _fovy;
    float _nearPlane;
    float _farPlane;
};

inline PerspectiveCamera::PerspectiveCamera(float aspectRatio, float fovy, float nearPlane, float farPlane) :
    _aspectRatio(aspectRatio),
    _fovy(fovy),
    _nearPlane(nearPlane),
    _farPlane(farPlane) {
    mUpdateProjectionMatrix();
}

inline void PerspectiveCamera::setAspectRatio(const float aspectRatio) {
    _aspectRatio = aspectRatio;
    mUpdateProjectionMatrix();
}

inline float PerspectiveCamera::getVerticalFOV() const {
    return _fovy;
}

inline void PerspectiveCamera::setVerticalFOV(const float fovy) {
    _fovy = fovy;
    mUpdateProjectionMatrix();
}

inline void PerspectiveCamera::setNearClipPlane(const float near) {
    _nearPlane = near;
    mUpdateProjectionMatrix();
}

inline void PerspectiveCamera::setFarClipPlane(const float far) {
    _farPlane = far;
    mUpdateProjectionMatrix();
}

inline void PerspectiveCamera::mUpdateProjectionMatrix() {
    mProjectionMatrix = glm::perspective(glm::radians(_fovy), _aspectRatio, _nearPlane, _farPlane);
    mProjectionMatrix[1][1] *= -1;
}

#endif //LUCUS_PERSPECTIVECAMERA_H
