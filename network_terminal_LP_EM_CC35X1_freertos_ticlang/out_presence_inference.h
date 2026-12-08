#ifndef OUT_PRESENCE_INFERENCE_H_
#define OUT_PRESENCE_INFERENCE_H_

#include <stdint.h>
#include "wlan_if.h"

/* Through-wall / out-of-room presence detector.
 * Same window/model shape as presence_inference.h, but with an added
 * DC/clutter-removal preprocessing step (see out_presence_inference.c)
 * to match the OutRoomDataset_clutterfix-trained model.
 *
 * One call to out_presence_inference_push() returns -1 until WIN_SIZE
 * packets have been collected, then returns 0 (no presence) or 1 (presence). */
#define OUT_PRESENCE_WIN_SIZE   128
#define OUT_PRESENCE_NUM_SC     52

/*
 * Feed one CSI packet into the out-of-room inference engine.
 *
 * Returns:
 *   -1  : window not yet full, no result ready
 *    0  : no presence detected
 *    1  : presence detected
 */
int out_presence_inference_push(const WlanGetCSIData_t *pCsiData);

/* Reset the accumulation buffer (e.g. when CSI is restarted). */
void out_presence_inference_reset(void);

#endif /* OUT_PRESENCE_INFERENCE_H_ */
