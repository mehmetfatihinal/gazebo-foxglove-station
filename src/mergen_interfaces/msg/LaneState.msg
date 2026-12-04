std_msgs/Header header

bool detected
string mode              # "red_black" | "dark_lane"
string state             # "tracking" | "holding" | "searching"

# İşaret sözleşmesi:
# angle_deg > 0   -> şerit sağa yatık / burun sağa dönmeli (veya araç sola yatık; algılayıcı moduna göre normalize)
# lateral_norm > 0 -> şerit görüntünün sağında -> sağa öteleme (+sway) gerekir
float32 angle_deg
float32 lateral_norm     # -1.0 .. +1.0 (yarım genişliğe normalize)
float32 confidence       # 0.0 .. 1.0
float32 area_ratio       # ROI içindeki maske alanı oranı
float32 altitude_est_m   # Bilinen 15 cm şeritten tahmini taban irtifası (0 = yok)

# 90° köşe göstergesi (kırmızı-siyah parkur modu)
bool corner_detected
int8 corner_dir          # +1 sağ, -1 sol, 0 bilinmiyor
float32 corner_proximity # 0.0 .. 1.0 (1 = en alt bantta)
float32 corner_confidence
string reason            # Tespit başarısızsa teşhis sebebi
