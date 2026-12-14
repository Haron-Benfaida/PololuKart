/**********************************************************************
 * controla_myo_uart_nrf52840.ino
 *
 * Myo armband -> BLE -> SparkFun Pro nRF52840 Mini -> UART -> Pololu 3pi+ 2040
 *
 * Port of controla_myo_uart.ino (ESP32 + sparthan-myo) to the nRF52840,
 * using the Adafruit nRF52 core's Bluefruit library instead of sparthan-myo
 * (sparthan-myo only builds on ESP32). The EMG path is the same as the ESP32
 * version. The IMU path is new.
 *   - Myo: never sleep, raw EMG on, IMU data on, classifier off, short vibrate
 *   - UART: 230400 baud 8N1, one ASCII line per sample, two line types:
 *       EMG "seq,e0,e1,e2,e3,e4,e5,e6,e7\n"  200 lines/s. seq 0..65535, e = int8 raw EMG.
 *       IMU "A,seq,ax,ay,az\n"               up to 50 lines/s, only while the IMU gate
 *           (below) is open. Own seq 0..65535, +1 per line sent, so a gap is a lost line.
 *           a = int16 accelerometer in Myo sensor axes, 2048 = 1 g.
 *     A receiver tells them apart by the first character: digit = EMG, 'A' = IMU.
 *     Longest lines are 46 and 29 bytes: 200 x 46 + 50 x 29 = 10650 bytes/s
 *     = 106.5 kbit/s at 10 bits per byte, 46% of 230400 baud.
 *
 * Board:  Tools > Board > SparkFun Pro nRF52840 Mini
 *         (Adafruit nRF52 core + SparkFun board definition)
 *
 * Wiring (both boards are 3.3 V logic):
 *   Mini pin 17 (Serial1 TX) -> 3pi+ UART RX
 *   Mini pin 15 (Serial1 RX) <- 3pi+ UART TX   (only if the 3pi+ talks back)
 *   Mini GND                 -- 3pi+ GND        (required)
 *
 * USB "Serial" is debug output only (any baud in the Serial Monitor).
 **********************************************************************/
#include <bluefruit.h>

/* ---------------- IMU gate ----------------
 * The sketch sends accelerometer samples to the 3pi+ only while the forearm angle from rest
 * (arm hanging straight down) is more than RAISE_THRESHOLD_DEG. Below that, it drops them.
 * The angle comes from gravity as the accelerometer sees it:
 *   angle = acos(REST_SIGN * a[FOREARM_AXIS] / |a|)
 * 0 = arm hanging, 90 = forearm horizontal (elbow curled), 180 = arm straight up. */
#define RAISE_THRESHOLD_DEG   20.0f   // gate opens above this angle
#define RAISE_HYSTERESIS_DEG   5.0f   // and closes again below RAISE_THRESHOLD_DEG minus this

/* Forearm axis. Assumption, not checked on hardware: the accelerometer +x axis runs along the
 * forearm and points toward the elbow. Then x points up when the arm hangs, and at rest a is about
 * (+2048, 0, 0) at any band rotation. myohw.h does not describe the accelerometer axes. It only
 * says that the Myo's +x axis points toward the wrist or toward the elbow (myohw_x_direction_t),
 * and it names no default.
 * Check: hang the arm. The USB debug line must show angle near 0 and accel near 2048,0,0.
 * Angle near 180: flip REST_SIGN. Gravity on y or z: change FOREARM_AXIS. */
#define FOREARM_AXIS   0      // accelerometer index: 0 = x, 1 = y, 2 = z
#define REST_SIGN      (+1)   // sign of a[FOREARM_AXIS] with the arm hanging

/* ---------------- Myo BLE protocol (values from myohw.h) ----------------
 * Myo UUIDs are d506XXXX-a904-deb9-4748-2c7f4a124842. Bluefruit takes
 * 128-bit UUIDs least-significant byte first, and keeps a pointer to the
 * array, so these must stay global/static. */
#define MYO_UUID(lo, hi) { 0x42, 0x48, 0x12, 0x4a, 0x7f, 0x2c, 0x48, 0x47, \
                           0xb9, 0xde, 0x04, 0xa9, (lo), (hi), 0x06, 0xd5 }

static const uint8_t UUID_CONTROL_SVC[16] = MYO_UUID(0x01, 0x00); // d5060001 control service
static const uint8_t UUID_COMMAND_CHR[16] = MYO_UUID(0x01, 0x04); // d5060401 command (write)
static const uint8_t UUID_EMG_SVC[16]     = MYO_UUID(0x05, 0x00); // d5060005 EMG service
static const uint8_t UUID_EMG0_CHR[16]    = MYO_UUID(0x05, 0x01); // d5060105 EMG data 0 (notify)
static const uint8_t UUID_EMG1_CHR[16]    = MYO_UUID(0x05, 0x02); // d5060205 EMG data 1
static const uint8_t UUID_EMG2_CHR[16]    = MYO_UUID(0x05, 0x03); // d5060305 EMG data 2
static const uint8_t UUID_EMG3_CHR[16]    = MYO_UUID(0x05, 0x04); // d5060405 EMG data 3
static const uint8_t UUID_IMU_SVC[16]     = MYO_UUID(0x02, 0x00); // d5060002 IMU service
static const uint8_t UUID_IMU_CHR[16]     = MYO_UUID(0x02, 0x04); // d5060402 IMU data (notify)

// Command bytes: {command, payload_size, payload...}, same as sparthan-myo
static const uint8_t CMD_NEVER_SLEEP[]   = { 0x09, 0x01, 0x01 };             // set_sleep_mode(never_sleep)
static const uint8_t CMD_EMG_RAW_IMU[]   = { 0x01, 0x03, 0x03, 0x01, 0x00 }; // set_mode(emg raw, imu send_data, classifier off)
static const uint8_t CMD_VIBRATE_SHORT[] = { 0x03, 0x01, 0x01 };             // vibrate(short)

#define MYO_NUM_EMG_SENSORS   8
#define MYO_EMG_PACKET_LEN    16   // two samples of 8 x int8 per notification
#define MYO_IMU_PACKET_LEN    20   // myohw_imu_data_t: int16 quaternion w,x,y,z, accelerometer[3], gyroscope[3]
#define MYO_IMU_ACCEL_OFFSET  8    // byte offset of accelerometer[0]. Scale: 2048 per g (MYOHW_ACCELEROMETER_SCALE)

/* ---------------- UART to the 3pi+ ---------------- */
#define POLOLU_BAUD 230400         // Serial1: TX = pin 17, RX = pin 15 (board variant)

/* ---------------- UART self-test (loopback) ----------------
 * Put a jumper wire from pin 17 (TX) to pin 15 (RX). The sketch then reads its
 * own UART output back and prints once per second on USB Serial how many lines
 * came back, how many were malformed, and how many gaps the sequence numbers show.
 * The test only adds reading on pin 15. It does not change the output on pin 17, so it
 * can stay on with the 3pi+ wired up. Then it reports rx=0/s unless the 3pi+ sends. */
#define UART_LOOPBACK_TEST 1

/* ---------------- BLE client objects ---------------- */
BLEClientService        myoCtrlSvc(UUID_CONTROL_SVC);
BLEClientCharacteristic myoCmdChr(UUID_COMMAND_CHR);

BLEClientService        myoEmgSvc(UUID_EMG_SVC);
BLEClientCharacteristic myoEmg0(UUID_EMG0_CHR);
BLEClientCharacteristic myoEmg1(UUID_EMG1_CHR);
BLEClientCharacteristic myoEmg2(UUID_EMG2_CHR);
BLEClientCharacteristic myoEmg3(UUID_EMG3_CHR);
BLEClientCharacteristic* const emgChrs[4] = { &myoEmg0, &myoEmg1, &myoEmg2, &myoEmg3 };

BLEClientService        myoImuSvc(UUID_IMU_SVC);
BLEClientCharacteristic myoImuChr(UUID_IMU_CHR);

static uint16_t sequence = 0;
static volatile uint32_t count = 0;       // EMG samples sent to the 3pi+
static volatile bool streaming = false;   // true once EMG notifications are on
static uint32_t last_scan_kick_ms = 0;

static uint16_t imu_sequence = 0;
static volatile uint32_t imu_count = 0;      // IMU lines sent to the 3pi+
static volatile bool imu_gate_open = false;
static volatile float forearm_angle = 0;     // degrees from hanging, latest IMU sample
static int16_t last_accel[3];                // latest accelerometer sample, for the debug line

/* ---------------- EMG -> UART (same format as the ESP32 version) ---------------- */
void send_emg_sample(const int8_t *sample, size_t len)
{
  char line[64];
  int chars_sofar = snprintf(line, sizeof(line), "%u", (unsigned)sequence);
  for (size_t i = 0; i < len; i++)
  {
    chars_sofar += snprintf(line + chars_sofar, sizeof(line) - chars_sofar, ",%d", (int)sample[i]);
  }
  line[chars_sofar++] = '\n';            // max line is 46 chars, fits in 64

  Serial1.write((const uint8_t *)line, chars_sofar);

  sequence++;
  count++;
}

void emg_notify_cb(BLEClientCharacteristic *chr, uint8_t *data, uint16_t len)
{
  (void)chr;
  if (len != MYO_EMG_PACKET_LEN) {
    return;
  }
  send_emg_sample((const int8_t *)data, MYO_NUM_EMG_SENSORS);
  send_emg_sample((const int8_t *)data + MYO_NUM_EMG_SENSORS, MYO_NUM_EMG_SENSORS);
}

/* ---------------- IMU -> gate -> UART ---------------- */
void imu_notify_cb(BLEClientCharacteristic *chr, uint8_t *data, uint16_t len)
{
  (void)chr;
  if (len != MYO_IMU_PACKET_LEN) {
    return;
  }
  int16_t a[3];
  memcpy(a, data + MYO_IMU_ACCEL_OFFSET, sizeof(a));   // little-endian, same as the nRF52840
  memcpy(last_accel, a, sizeof(a));
  float norm = sqrtf((float)a[0] * a[0] + (float)a[1] * a[1] + (float)a[2] * a[2]);
  if (norm == 0) {
    return;
  }
  float angle = degrees(acosf(constrain(REST_SIGN * a[FOREARM_AXIS] / norm, -1.0f, 1.0f)));
  forearm_angle = angle;
  if (angle > RAISE_THRESHOLD_DEG) {
    imu_gate_open = true;
  } else if (angle < RAISE_THRESHOLD_DEG - RAISE_HYSTERESIS_DEG) {
    imu_gate_open = false;
  }
  if (!imu_gate_open) {
    return;                                  // arm at rest: drop the sample
  }
  char line[32];                             // max line "A,65535,-32768,-32768,-32768\n" is 29 chars
  int n = snprintf(line, sizeof(line), "A,%u,%d,%d,%d\n", (unsigned)imu_sequence, a[0], a[1], a[2]);
  Serial1.write((const uint8_t *)line, n);
  int16_t q[4];
  memcpy(q, data, sizeof(q));                // bytes 0..7: Myo 9-axis fused quaternion (scale 16384)
  char qline[44];
  int qn = snprintf(qline, sizeof(qline), "Q,%u,%d,%d,%d,%d\n",
                    (unsigned)imu_sequence, q[0], q[1], q[2], q[3]);
  Serial1.write((const uint8_t *)qline, qn);
  imu_sequence++;
  imu_count++;
}

#if UART_LOOPBACK_TEST
/* ---------------- UART loopback checker ---------------- */
static char     lb_line[64];
static size_t   lb_len = 0;
static bool     lb_overflow = false;
static int32_t  lb_last_seq = -1, lb_last_imu_seq = -1;
static uint32_t lb_lines = 0, lb_imu_lines = 0, lb_bad = 0, lb_gaps = 0;
static char     lb_sample[64] = "";

// A good line is exactly n comma-separated integers: seq (0..65535), then n-1 values in lo..hi.
// EMG: 9 integers, values -128..127. IMU: "A," then 4 integers, values -32768..32767.
static bool parse_line(const char *s, long v[9], int n, long lo, long hi)
{
  const char *p = s;
  for (int i = 0; i < n; i++) {
    char *end;
    v[i] = strtol(p, &end, 10);
    if (end == p) return false;
    p = end;
    if (i < n - 1) {
      if (*p != ',') return false;
      p++;
    }
  }
  if (*p != '\0' || v[0] < 0 || v[0] > 65535) return false;
  for (int i = 1; i < n; i++) {
    if (v[i] < lo || v[i] > hi) return false;
  }
  return true;
}

static void check_line(const char *s)
{
  long v[9];
  bool imu = (s[0] == 'A' && s[1] == ',');
  bool ok = imu ? parse_line(s + 2, v, 4, -32768, 32767) : parse_line(s, v, 9, -128, 127);
  int32_t *last_seq = imu ? &lb_last_imu_seq : &lb_last_seq;
  if (imu) {
    lb_imu_lines++;
  } else {
    lb_lines++;
  }
  if (!ok) {
    lb_bad++;
    return;
  }
  if (*last_seq >= 0 && v[0] != ((*last_seq + 1) & 0xFFFF)) {
    lb_gaps++;
  }
  *last_seq = v[0];
  if (!imu) {
    strncpy(lb_sample, s, sizeof(lb_sample) - 1);
  }
}

static void poll_uart_loopback()
{
  while (Serial1.available()) {
    char c = (char)Serial1.read();
    if (c == '\n') {
      if (lb_overflow) {        // line longer than any valid line
        lb_lines++;
        lb_bad++;
      } else {
        lb_line[lb_len] = '\0';
        check_line(lb_line);
      }
      lb_len = 0;
      lb_overflow = false;
    } else if (lb_len < sizeof(lb_line) - 1) {
      lb_line[lb_len++] = c;
    } else {
      lb_overflow = true;
    }
  }
}
#endif

/* ---------------- Myo helpers ---------------- */
static bool myo_command(const uint8_t *cmd, uint16_t len, const char *what)
{
  // write-without-response, the same write type sparthan-myo uses on ESP32
  uint16_t n = myoCmdChr.write(cmd, len);
  Serial.printf("  %-22s %s\n", what, (n == len) ? "sent" : "FAILED");
  return n == len;
}

static void print_addr(const uint8_t addr[6])
{
  for (int i = 5; i >= 0; i--) {
    Serial.printf("%02X%s", addr[i], i ? ":" : "");
  }
}

/* ---------------- BLE callbacks ---------------- */
void scan_cb(ble_gap_evt_adv_report_t *report)
{
  // Scanner.filterUuid() only passes devices advertising the Myo control service
  Serial.print("Myo found: ");
  print_addr(report->peer_addr.addr);
  Serial.printf("  RSSI %d dBm, connecting...\n", report->rssi);
  last_scan_kick_ms = millis();
  // The scanner pauses after each report and does not resume by itself (Adafruit nRF52 core 1.7.0,
  // BLEScanner.cpp resume() and line 377). So if the connect call fails, resume the scan here.
  if (!Bluefruit.Central.connect(report)) {
    Bluefruit.Scanner.resume();
  }
}

void connect_cb(uint16_t conn_handle)
{
  Serial.println("Connected. Discovering Myo services...");

  if (!myoCtrlSvc.discover(conn_handle) || !myoCmdChr.discover()) {
    Serial.println(" - ERROR: control service / command characteristic not found");
    Bluefruit.disconnect(conn_handle);
    return;
  }
  if (!myoEmgSvc.discover(conn_handle)) {
    Serial.println(" - ERROR: EMG service not found");
    Bluefruit.disconnect(conn_handle);
    return;
  }
  int found = 0;
  for (int i = 0; i < 4; i++) {
    if (emgChrs[i]->discover()) {
      found++;
    } else {
      Serial.printf(" - ERROR: EMG characteristic %d not found\n", i);
    }
  }
  // Stream only with all 4 EMG characteristics: together they carry the 200 samples/s.
  // With fewer, samples go missing, and seq shows no gap because it counts lines sent.
  if (found < 4) {
    Bluefruit.disconnect(conn_handle);
    return;
  }
  // EMG still streams without the IMU
  bool imu = myoImuSvc.discover(conn_handle) && myoImuChr.discover();
  if (!imu) {
    Serial.println(" - ERROR: IMU service / data characteristic not found");
  }

  delay(100);   // same settle time as the ESP32 version

  Serial.println("Configuring Myo:");
  myo_command(CMD_NEVER_SLEEP, sizeof(CMD_NEVER_SLEEP), "sleep mode = never");
  myo_command(CMD_EMG_RAW_IMU, sizeof(CMD_EMG_RAW_IMU), "mode = raw EMG + IMU");

  int enabled = 0;
  for (int i = 0; i < 4; i++) {
    if (emgChrs[i]->discovered() && emgChrs[i]->enableNotify()) {
      enabled++;
    } else {
      Serial.printf(" - ERROR: could not enable notify on EMG characteristic %d\n", i);
    }
  }
  Serial.printf("  EMG notifications on: %d/4\n", enabled);
  imu = imu && myoImuChr.enableNotify();
  Serial.printf("  IMU notifications %s\n", imu ? "on" : "OFF");

  myo_command(CMD_VIBRATE_SHORT, sizeof(CMD_VIBRATE_SHORT), "vibrate (short)");

  streaming = (enabled == 4);
  Serial.println(streaming ? " Streaming RAW EMG" : " - ERROR: fewer than 4 EMG streams on");
  if (!streaming) {
    Bluefruit.disconnect(conn_handle);
  }
}

void disconnect_cb(uint16_t conn_handle, uint8_t reason)
{
  (void)conn_handle;
  streaming = false;
  imu_gate_open = false;
  last_scan_kick_ms = millis();
  Serial.printf("Disconnected (reason 0x%02X). Scanning for Myo again...\n", reason);
  // Scanner.restartOnDisconnect(true) restarts the scan automatically
}

/********************************************************************************************************
    ARDUINO SKETCH
 ********************************************************************************************************/

void setup()
{
  Serial.begin(115200);          // USB CDC debug
  // Wait up to 2 s for the Serial Monitor, so that it shows the startup and connect messages.
  // Without the Serial Monitor (for example on battery), continue after 2 s.
  while (!Serial && millis() < 2000) {
    delay(10);
  }
  Serial1.begin(POLOLU_BAUD);    // to the 3pi+ (TX pin 17, RX pin 15)

  // One central link, with large buffers so 100 EMG + 50 IMU notifications/s keep up
  Bluefruit.configCentralBandwidth(BANDWIDTH_MAX);
  Bluefruit.begin(0, 1);         // 0 peripheral links, 1 central link
  Bluefruit.setName("Myo-nRF52840");

  // Client characteristics attach to the service begin()'d just before them
  myoCtrlSvc.begin();
  myoCmdChr.begin();

  myoEmgSvc.begin();
  for (int i = 0; i < 4; i++) {
    emgChrs[i]->setNotifyCallback(emg_notify_cb);
    emgChrs[i]->begin();
  }

  // Bluefruit queues both notify callbacks to its one callback task (AdaCallback),
  // so EMG and IMU lines do not interleave on Serial1
  myoImuSvc.begin();
  myoImuChr.setNotifyCallback(imu_notify_cb);
  myoImuChr.begin();

  Bluefruit.Central.setConnInterval(6, 12);   // 7.5-15 ms (units of 1.25 ms)
  Bluefruit.Central.setConnectCallback(connect_cb);
  Bluefruit.Central.setDisconnectCallback(disconnect_cb);

  Bluefruit.Scanner.setRxCallback(scan_cb);
  Bluefruit.Scanner.restartOnDisconnect(true);
  Bluefruit.Scanner.filterUuid(myoCtrlSvc.uuid);
  Bluefruit.Scanner.useActiveScan(true);       // sparthan-myo also scans actively
  Bluefruit.Scanner.setInterval(160, 80);      // 100 ms interval, 50 ms window
  Bluefruit.Scanner.start(0);                  // 0 = no time-out. Central.connect() uses the same scan parameters.
  last_scan_kick_ms = millis();

  Serial.println("Scanning for Myo...");
}

void loop()
{
  static uint32_t last_ms = 0, last_count = 0, last_imu_count = 0;
#if UART_LOOPBACK_TEST
  static uint32_t last_lb_lines = 0, last_lb_imu_lines = 0;
  poll_uart_loopback();
#endif
  if (millis() - last_ms >= 1000) {
    uint32_t c = count, ic = imu_count;        // snapshot. The callbacks run in the BLE callback task.
    Serial.printf("rate=%lu/s  imu=%lu/s  angle=%.0f deg  accel=%d,%d,%d  gate=%s%s\n",
                  (unsigned long)(c - last_count), (unsigned long)(ic - last_imu_count), forearm_angle,
                  last_accel[0], last_accel[1], last_accel[2],
                  imu_gate_open ? "open" : "closed", streaming ? "" : " (not streaming)");
#if UART_LOOPBACK_TEST
    Serial.printf("  uart loopback: rx=%lu/s  imu_rx=%lu/s  bad=%lu  seq_gaps=%lu  last: %s\n",
                  (unsigned long)(lb_lines - last_lb_lines), (unsigned long)(lb_imu_lines - last_lb_imu_lines),
                  (unsigned long)lb_bad, (unsigned long)lb_gaps, lb_sample[0] ? lb_sample : "(none)");
    last_lb_lines = lb_lines;
    last_lb_imu_lines = lb_imu_lines;
#endif
    last_count = c;
    last_imu_count = ic;
    last_ms = millis();
  }

  // Fallback: restart the scanner if it has stopped. isRunning() stays true while the scanner pauses
  // after a report and while a connect attempt waits, so this restart does not fire in those cases.
  if (!Bluefruit.Central.connected() && !Bluefruit.Scanner.isRunning()
      && millis() - last_scan_kick_ms > 5000) {
    Serial.println("Scanner idle, restarting scan...");
    Bluefruit.Scanner.start(0);
    last_scan_kick_ms = millis();
  }

#if UART_LOOPBACK_TEST
  delay(1);    // Serial1 has a 64-byte receive buffer (about 3 ms at 230400 baud). Drain it often.
#else
  delay(10);
#endif
}
