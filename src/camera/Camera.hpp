#ifndef START_CAMERA_H
#define START_CAMERA_H

#include <glm/glm.hpp>
#include <glm/ext/matrix_transform.hpp>
#include <glm/gtc/constants.hpp>

class Camera {
public:
    virtual ~Camera() = default;

    virtual void recomputeOrientation() = 0;

    virtual void moveForward(float movementFactor) = 0;

    virtual void moveBackward(float movementFactor) = 0;

    virtual void rotate(float dTheta, float dPhi);

    void computeViewMatrix() {
        mViewMatrix = glm::lookAt(mCameraPosition, mCameraLookAtPoint, mCameraUp);
    }

    [[nodiscard]] glm::mat4 getProjectionMatrix() const {
        return mProjectionMatrix;
    }

    [[nodiscard]] glm::mat4 getViewMatrix() const {
        return mViewMatrix;
    }

    [[nodiscard]] glm::vec3 getPosition() const {
        return mCameraPosition;
    }

    [[nodiscard]] glm::vec3 getDirection() const {
        return mCameraDirection;
    }

    [[nodiscard]] glm::vec3 getLookAtPoint() const {
        return mCameraLookAtPoint;
    }

    [[nodiscard]] glm::vec3 getUpVector() const {
        return mCameraUp;
    }

    [[nodiscard]] float getCameraTheta() const {
        return mCameraTheta;
    }

    [[nodiscard]] float getCameraPhi() const {
        return mCameraPhi;
    }

    [[nodiscard]] float getCameraRadius() const {
        return mCameraRadius;
    }

    void setPosition(const glm::vec3 position) {
        mCameraPosition = position;
    }

    void setLookAtPoint(const glm::vec3 lookAt) {
        mCameraLookAtPoint = lookAt;
    }

    void setUpVector(const glm::vec3 upVector) {
        mCameraUp = upVector;
    }

    void setTheta(const float theta) {
        mCameraTheta = theta;
    }

    void setPhi(const float phi) {
        mCameraPhi = phi;
    }

    void setRadius(const float radius) {
        mCameraRadius = radius;
    }

protected:
    Camera();

    glm::mat4 mProjectionMatrix;
    glm::mat4 mViewMatrix;
    glm::vec3 mCameraPosition;
    glm::vec3 mCameraDirection;
    glm::vec3 mCameraLookAtPoint;
    glm::vec3 mCameraUp;
    float mCameraTheta;
    float mCameraPhi;
    float mCameraRadius;

private:
    void _clampCameraPhi();
};

inline Camera::Camera() :
    mProjectionMatrix(glm::mat4(1.0f)),
    mViewMatrix(glm::mat4(1.0f)),
    mCameraPosition(glm::vec3(0.0f, 0.0f, 0.0f)),
    mCameraDirection(glm::vec3(0.0f, 0.0f, -1.0f)),
    mCameraLookAtPoint(glm::vec3(0.0f, 0.0f, -1.0f)),
    mCameraUp(glm::vec3(0.0f, 1.0f, 0.0f)),
    mCameraTheta(0.0f),
    mCameraPhi(glm::pi<float>() / 2.0f),
    mCameraRadius(1.0f)
{
}

inline void Camera::rotate(const float dTheta, const float dPhi)
{
    mCameraTheta += dTheta;
    mCameraPhi += dPhi;
    _clampCameraPhi();
    recomputeOrientation();
}

inline void Camera::_clampCameraPhi()
{
    if (mCameraPhi <= 0.0f) mCameraPhi = 0.0f + 0.001f;
    if (mCameraPhi >= glm::pi<float>()) mCameraPhi = glm::pi<float>() - 0.001f;
}

#endif //START_CAMERA_H
