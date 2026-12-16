package vendor.miniv.ai;

import android.os.ParcelFileDescriptor;

@VintfStability
parcelable MiniVImage {
    String streamId;
    long frameId;
    ParcelFileDescriptor jpeg;
}
