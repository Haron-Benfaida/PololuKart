import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow as tf

from features import CLASS_ORIG_IDS, emg_frontend_nhwc_f32

XS_STAGES = [
    ("T", 8, 5, 2),
    ("T", 8, 3, 2),
    ("T", 12, 3, 2),
    ("R", 8, 1, 1),
]


def _circ_pad_pod(x):
    return tf.keras.layers.Concatenate(axis=2)([x[:, :, -1:, :], x, x[:, :, :1, :]])


def build_xs_keras(weights: dict[str, np.ndarray], window_len: int = 32) -> tf.keras.Model:
    inp = tf.keras.Input(shape=(window_len, 8, 4), batch_size=1, name="emg_fe")
    x = inp
    assigns = []
    for i, (kind, c_out, k_t, s_t) in enumerate(XS_STAGES):
        if kind == "T":
            pad_t = k_t // 2
            x = tf.keras.layers.ZeroPadding2D(((pad_t, pad_t), (0, 0)))(x)
            conv = tf.keras.layers.Conv2D(c_out, (k_t, 1), strides=(s_t, 1), padding="valid")
            x = tf.keras.layers.ReLU(max_value=6.0)(conv(x))
            assigns.append((conv, f"backbone.{i}.0"))
        else:
            x = _circ_pad_pod(x)
            conv = tf.keras.layers.Conv2D(c_out, (1, 3), strides=(1, 1), padding="valid")
            x = tf.keras.layers.ReLU(max_value=6.0)(conv(x))
            assigns.append((conv, f"backbone.{i}.1"))

    t_out = int(x.shape[1])
    x = tf.keras.layers.AveragePooling2D((t_out, 1), strides=(1, 1), padding="valid")(x)
    model = tf.keras.Model(inputs=inp, outputs=x)
    for conv, prefix in assigns:
        w = np.transpose(weights[f"{prefix}.weight"], (2, 3, 1, 0))  # oihw to hwio
        conv.set_weights([w, weights[f"{prefix}.bias"]])
    return model


def write_c_header(tflite_bytes: bytes, out_h: Path, array_name: str = "kModelXs5cW32"):
    lines = [
        "#ifndef MODEL_XS_5C_W32_H_",
        "#define MODEL_XS_5C_W32_H_",
        "",
        "#include <stdint.h>",
        "",
        f"#define MODEL_XS_5C_W32_LEN {len(tflite_bytes)}u",
        "",
        f"static const unsigned char {array_name}[] __attribute__((aligned(16))) = {{",
    ]
    for i in range(0, len(tflite_bytes), 16):
        chunk = ", ".join(f"0x{b:02x}" for b in tflite_bytes[i : i + 16])
        lines.append(f"  {chunk},")
    lines += ["};", "", "#endif", ""]
    out_h.write_text("\n".join(lines))


def export_int8(weights_npz: Path, cache_npz: Path, out_tflite: Path, out_header: Path | None, window_len: int = 32):
    w = dict(np.load(weights_npz))
    cache = dict(np.load(cache_npz))
    mask = np.isin(cache["pre_train_y"], CLASS_ORIG_IDS)
    pre_x = cache["pre_train_x"][mask][:, -window_len:, :]
    pre_y = cache["pre_train_y"][mask]
    pre_sub = cache["pre_train_sub"][mask]

    rng = np.random.default_rng(42)
    rep_idx = np.concatenate([
        rng.choice(np.flatnonzero((pre_sub == s) & (pre_y == c)), size=10, replace=False)
        for s in np.unique(pre_sub) for c in CLASS_ORIG_IDS
    ])  # stratified pretrain only no eval leakage
    rng.shuffle(rep_idx)
    rep_fe = emg_frontend_nhwc_f32(pre_x[rep_idx])

    keras_model = build_xs_keras(w, window_len=window_len)
    conv = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: ([rep_fe[i : i + 1]] for i in range(len(rep_fe)))
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    tflite_bytes = conv.convert()
    out_tflite.write_bytes(tflite_bytes)

    interp = tf.lite.Interpreter(
        model_content=tflite_bytes,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    interp.allocate_tensors()
    ops = Counter(op["op_name"] for op in interp._get_ops_details() if op["op_name"] != "DELEGATE")
    in_s, in_zp = interp.get_input_details()[0]["quantization"]
    out_s, out_zp = interp.get_output_details()[0]["quantization"]
    m128 = round(65536.0 / (128.0 * in_s))  # q16 input mult for emg dsp
    print(f"exported {len(tflite_bytes)} B | ops={dict(ops)} | in_s={in_s:.7f} in_zp={in_zp} m128={m128} | out_zp={out_zp}")
    if out_header is not None:
        write_c_header(tflite_bytes, out_header)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out-tflite", type=Path, default=Path("qarepvgg_xs_w32_int8.tflite"))
    p.add_argument("--out-header", type=Path, default=None)
    p.add_argument("--window", type=int, default=32)
    args = p.parse_args()
    export_int8(args.weights, args.cache, args.out_tflite, args.out_header, args.window)
