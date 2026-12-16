package vendor.miniv.ai;

@VintfStability
oneway interface IMiniVVlmCallback {
    void onToken(String requestId, String token);
    void onComplete(String requestId);
    void onError(String requestId, String reason);
}
