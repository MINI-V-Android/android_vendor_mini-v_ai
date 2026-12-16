package vendor.miniv.ai.eyeson;

@VintfStability
parcelable EyesOnFrameResult {
    int status;
    String streamId;
    long frameId;
    long inferenceNs;
    // Groups of 6 floats: COCO class ID, confidence, left, top, right, bottom.
    float[] boxes;
}
