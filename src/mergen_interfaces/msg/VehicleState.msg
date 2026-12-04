std_msgs/Header header

# Araç genel durumu (donanımdan bağımsız sözleşme)
bool armed
bool estop_active
string active_control_source   # "estop" | "manual" | "autonomy" | "idle"
string driver_name             # "fake_rov" | "mavros" | "custom_mcu" vb.

# Yönelim ve derinlik (derece / metre)
float32 roll_deg               # + sancak (sağ) aşağı
float32 pitch_deg              # + burun yukarı
float32 yaw_deg                # 0..360 (kuzey/başlangıç referansı, + saat yönü)
float32 depth_m                # 0 = yüzey, + aşağı (dalış)
float32 target_depth_m
float32 target_yaw_deg

# 8 motor normalize çıkışları (-1.0 .. +1.0)
# M1..M4: yatay 45° X itiş (ön-sağ, ön-sol, arka-sağ, arka-sol)
# M5..M8: dikey batış (ön-sağ, ön-sol, arka-sağ, arka-sol)
float32[8] thruster_efforts

# Güç ve sağlık
float32 battery_voltage
