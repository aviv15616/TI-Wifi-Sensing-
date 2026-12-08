#ifndef PRESENCE_INFERENCE_H_
#define PRESENCE_INFERENCE_H_

#include <stdint.h>
#include "wlan_if.h"

/* Number of CSI packets accumulated before running inference.
 * One call to presence_inference_push() returns -1 until WIN_SIZE packets
 * have been collected, then returns 0 (no presence) or 1 (presence). */
#define PRESENCE_WIN_SIZE   128
#define PRESENCE_NUM_SC     52

/*
 * Feed one CSI packet into the inference engine.
 *
 * Returns:
 *   -1  : window not yet full, no result ready
 *    0  : no presence detected
 *    1  : presence detected
 */
int presence_inference_push(const WlanGetCSIData_t *pCsiData);

/* Reset the accumulation buffer (e.g. when CSI is restarted). */
void presence_inference_reset(void);

#endif /* PRESENCE_INFERENCE_H_ */
