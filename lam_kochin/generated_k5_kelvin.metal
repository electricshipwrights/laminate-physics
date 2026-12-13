#include <metal_stdlib>
using namespace metal;

inline int euclid_div(int a, int b) {
    int q = a / b;
    int r = a % b;
    if (r < 0) { if (b > 0) q--; else q++; }
    return q;
}
inline int euclid_mod(int a, int b) {
    int r = a % b;
    if (r < 0) { if (b > 0) r += b; else r -= b; }
    return r;
}

kernel void lam_kernel(
    device const float* in_buf [[buffer(0)]],
    device float* out_buf [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= 4096u) return;
    const float v_1 = in_buf[6144];
    const float v_2 = in_buf[(6144 + 1)];
    const float v_3 = in_buf[(6144 + 2)];
    const float v_4 = in_buf[((6144 + 2) + 1)];
    const bool v_5 = (in_buf[(((6144 + 2) + 1) + 1)] != 0.0f);
    const float v_6 = (v_1 * v_1);
    const float v_7 = (v_2 / v_6);
    const float v_8 = sqrt(max(0.0f, v_7));
    const float v_9 = (v_1 * 3.14159274f);
    const float v_10 = (v_8 / v_9);
    const float v_11 = (v_10 * 0.5f);
    const float v_12 = in_buf[(6149 + (((int)gid)) * 2)];
    const float v_13 = in_buf[((6149 + (((int)gid)) * 2) + 1)];
    const float v_14 = (v_4 - v_12);
    const float v_15 = (v_14 * 4.0f);
    const bool v_16 = (v_15 < 40.0f);
    const float v_17 = ((v_16) ? v_15 : 40.0f);
    const bool v_18 = (v_17 > -40.0f);
    const float v_19 = ((v_18) ? v_17 : -40.0f);
    const float v_20 = exp(v_19);
    const float v_21 = (v_20 + 1.0f);
    const float v_22 = (1.0f / v_21);
    const float v_23 = (v_22 * v_11);
    float acc_24 = 0.0f;
    for (int ri_25 = 0; ri_25 < 1024; ri_25++) {
        const float v_26 = in_buf[(0 + (ri_25) * 4)];
        const float v_27 = in_buf[((0 + (ri_25) * 4) + 1)];
        const float v_28 = in_buf[((0 + (ri_25) * 4) + 2)];
        const float v_29 = in_buf[(((0 + (ri_25) * 4) + 2) + 1)];
        const float v_30 = in_buf[(4096 + (ri_25) * 2)];
        const float v_31 = in_buf[((4096 + (ri_25) * 2) + 1)];
        const float v_32 = (v_27 + v_29);
        const float v_33 = (v_26 + v_28);
        const float v_34 = ((v_5) ? v_33 : v_26);
        const float v_35 = ((v_5) ? v_32 : v_27);
        const float v_36 = ((v_5) ? v_33 : v_28);
        const float v_37 = ((v_5) ? v_32 : v_29);
        const float v_38 = (v_30 * v_30);
        const float v_39 = (v_38 + v_7);
        const float v_40 = sqrt(max(0.0f, v_7));
        const float v_41 = sqrt(max(0.0f, v_39));
        const float v_42 = (v_30 * v_41);
        const float v_43 = (v_40 * v_41);
        const float v_44 = (v_39 / v_43);
        const float v_45 = (v_39 / v_3);
        const float v_46 = (v_45 * v_45);
        const float v_47 = (v_46 * v_46);
        const float v_48 = (v_47 * -1.0f);
        const float v_49 = exp(v_48);
        const float v_50 = (v_44 * v_49);
        const float v_51 = (v_50 * v_31);
        const float v_52 = (v_37 * v_51);
        const float v_53 = (v_36 * v_51);
        const float v_54 = (v_35 * v_51);
        const float v_55 = (v_34 * v_51);
        const float v_56 = (v_42 * v_13);
        const float v_57 = (v_43 * v_12);
        const float v_58 = (v_57 + v_56);
        const float v_59 = (v_57 - v_56);
        const float v_60 = cos(v_59);
        const float v_61 = sin(v_59);
        const float v_62 = cos(v_58);
        const float v_63 = sin(v_58);
        const float v_64 = (v_52 * v_61);
        const float v_65 = (v_53 * v_60);
        const float v_66 = (v_65 - v_64);
        const float v_67 = (v_60 * v_52);
        const float v_68 = (v_53 * v_61);
        const float v_69 = (v_68 + v_67);
        const float v_70 = (v_54 * v_63);
        const float v_71 = (v_55 * v_62);
        const float v_72 = (v_71 - v_70);
        const float v_73 = (v_62 * v_54);
        const float v_74 = (v_55 * v_63);
        const float v_75 = (v_74 + v_73);
        const float v_76 = (v_75 + v_69);
        const float v_77 = (acc_24 + v_76);
        acc_24 = v_77;
    }
    const float v_78 = (acc_24 * v_23);
    out_buf[(((int)gid) * 1)] = v_78;
}
