#ifndef LUCUS_ARCBALLCAMERA_H
#define LUCUS_ARCBALLCAMERA_H

#include "PerspectiveCamera.hpp"

class ArcBallCamera : public PerspectiveCamera {
public:
    explicit ArcBallCamera(float aspectRatio = 1.0f, float fovy = 45.0f, float nearPlane = 0.001f, float farPlane = 1000.0f);

    ~ArcBallCamera() override = default;

    void recomputeOrientation() override;

    void moveForward(float movementFactor) override;

    void moveBackward(float movementFactor) override;
};

inline ArcBallCamera::ArcBallCamera(const float aspectRatio, const float fovy, const float nearPlane, const float farPlane) :
    PerspectiveCamera(aspectRatio, fovy, nearPlane, farPlane) {
    ArcBallCamera::recomputeOrientation();
}

inline void ArcBallCamera::recomputeOrientation() {
    mCameraPosition.x =  mCameraRadius * glm::sin(mCameraTheta) * glm::sin(mCameraPhi) + mCameraLookAtPoint.x;
    mCameraPosition.y = -mCameraRadius * glm::cos(mCameraPhi)                          + mCameraLookAtPoint.y;
    mCameraPosition.z = -mCameraRadius * glm::cos(mCameraTheta) * glm::sin(mCameraPhi) + mCameraLookAtPoint.z;

    mCameraDirection = glm::normalize(mCameraLookAtPoint - mCameraPosition);

    computeViewMatrix();
}

inline void ArcBallCamera::moveForward(const float movementFactor) {
    mCameraRadius -= movementFactor;
    mCameraRadius = glm::max(mCameraRadius, 1.0f);
    recomputeOrientation();
}

inline void ArcBallCamera::moveBackward(float movementFactor) {
    mCameraRadius += movementFactor;
    recomputeOrientation();
}

#endif //LUCUS_ARCBALLCAMERA_H
