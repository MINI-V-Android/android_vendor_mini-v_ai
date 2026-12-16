package vendor.miniv.ai.eyeson;

import android.os.ParcelFileDescriptor;
import vendor.miniv.ai.eyeson.EyesOnFrameResult;

@VintfStability
interface IEyesOnHal {
    const int BUSY = 1;
    const int UNAVAILABLE = 2;

    // rgba is a read-only 640x640 RGBA8888 shared-memory buffer.
    EyesOnFrameResult detectFrame(String streamId, long frameId, long sourceReadyUs,
            long receivedNs, in ParcelFileDescriptor rgba);
}
