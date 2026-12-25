# hullabsorb-lab — Bao lồi random walk đối xứng và xác suất chưa hấp thụ gốc

Lab mô phỏng exact (thư viện chuẩn Python, không phụ thuộc ngoài) cho câu hỏi:
random walk đối xứng `S_n` trong mặt phẳng, bao lồi `H_n = conv(S_1..S_n)` của
các vị trí đã thăm — gốc tọa độ nằm **ngoài** `H_n`, trên **biên**, hay trong
**phần trong** (đã hấp thụ), với xác suất bao nhiêu theo `n`?

Cảm hứng từ abstract arXiv:2612.39201 (Zakhar Kabluchko, nộp 23/12/2026),
khẳng định khi `n → ∞`, ở chiều `d = 2`:

- `P[0 ∉ H_n] ~ exp(-D/2) · log n / sqrt(pi n)`
- `P[0 ∉ int H_n] ~ exp(+D/2) · log n / sqrt(pi n)`
- `D = sum_k P[S_k = 0] / k`, và hai xác suất tương đương nhau khi và chỉ khi
  phân phối bước nhảy không có nguyên tử.

Lab này **chỉ đọc abstract**: không tái lập chứng minh hay số liệu của tác giả.
Mô hình, định nghĩa và mọi con số dưới đây là của lab tự định nghĩa và tự
kiểm chứng.

## Ý tưởng cốt lõi: nén lịch sử thành nón góc

Các điểm đã thăm nằm trong một nửa mặt phẳng đóng qua gốc khi và chỉ khi gốc
chưa vào phần trong của bao lồi; nằm trong nửa mặt phẳng mở (và chưa từng
thăm gốc) khi và chỉ khi gốc nằm ngoài bao lồi. Vì vậy toàn bộ lịch sử nén
được thành **nón lồi đóng nhỏ nhất** sinh bởi các điểm đã thăm, mô tả bằng hai
tia cực biên nguyên thủy. Trạng thái DP exact:

```
(vị trí hiện tại, hạng góc của tia cực biên đầu, độ dài cung hạng, cờ đường thẳng, cờ đã thăm gốc)
```

Hướng nguyên thủy được xếp hạng theo góc; hướng đối diện cách đúng nửa danh
sách, nên cập nhật nón chỉ là số học nguyên trên khoảng hạng. Số đếm là số
nguyên exact, xác suất là `Fraction`. Khối lượng đã hấp thụ (phần trong) được
gộp riêng vì không bao giờ thoát ra. Monte Carlo cho `n` lớn dùng cùng cơ chế
nón với tia nguyên và dừng sớm khi hấp thụ.

## Phát hiện chính (benchmark 10 bảng)

- **Hội tụ tiệm cận cực chậm.** Với bước chéo `(±1,±1)` (`D = 0,220051` tính
  bằng chuỗi exact): tỉ số `P_out / tiệm cận` còn **1,350 ở n=22** (exact) và
  Monte Carlo còn **~1,24 ở n=16384**; tỉ số `P_notint / tiệm cận` là **1,812**
  ở n=22 và ~1,42 ở n=16384. Dạng hiệu chỉnh `log n + c` với `c ≈ 1,1` khớp
  phía ngoài tốt hơn hẳn dạng `log n` thuần ở mọi thang đã đo.
- **Phần biên thừa dai dẳng.** Tỉ lệ biên trong khối chưa hấp thụ phần trong
  là **0,402 ở n=22** (exact, dao động chẵn/lẻ rõ: n chẵn ~0,402, n lẻ
  ~0,397) so giới hạn dự đoán `1 - exp(-D) = 0,198`; Monte Carlo ở n=16384
  vẫn còn **0,301**. Chênh lệch hai xác suất của abstract là hiện tượng
  tiệm cận thật nhưng ở thang thực tế biên còn nặng gấp đôi giới hạn.
- **Biên chủ yếu do quay về gốc, không do đường đỡ.** Ở n=22, **91,8%** khối
  lượng biên có dính việc đã thăm gốc (55,4% chỉ thăm gốc, 36,4% thăm gốc +
  nửa mặt phẳng), chỉ **8,2%** là nửa mặt phẳng thuần và ~0% là đường thẳng.
  Ngay cả khi bước nhảy không có nguyên tử, các lần quay về gốc vẫn tạo gần
  như toàn bộ khối lượng biên ở n hữu hạn.
- **Bất biến tuyến tính exact.** Bước trục, bước chéo, bước kéo giãn `(±2,±1)`
  và bước xe `(±2,0)/(0,±2)` cho **số đếm ba loại trùng nhau từng đơn vị** ở
  mọi n đã kiểm (chúng là ảnh của nhau qua phép tuyến tính khả nghịch; hiệp
  phương sai khác nhau vẫn không đổi xác suất hấp thụ). Thứ quyết định là hình
  học nón, không phải thang hay độ kéo giãn.
- **Thứ hạng theo D gần đúng nhưng không tuyệt đối ở n hữu hạn.** Ở n=12:
  king8 (`D≈0,136`) có `P_out` cao nhất 0,587, rồi hex6 0,559, diag 0,527 —
  nhưng king9 (`D≈0,253`, nguyên tử 1/9 tại 0) vẫn có `P_out=0,537` cao hơn
  diag dù `D` lớn hơn. Bước chéo có trọng số lệch (3:1) hấp thụ chậm nhất
  trong nhóm không nguyên tử (`P_int=0,070` ở n=12 so 0,179 của king8).
- **Nguyên tử tại 0 bóp cả hai phía.** Thêm trọng số chờ `w` vào bước chéo:
  `w=0→8` làm `D` tăng 0,220→1,319, `P_out` ở n=12 giảm 0,527→0,225 và
  `P_int` sụp 0,121→0,004 (chờ đợi làm chậm hấp thụ, thăm gốc giết phía
  ngoài). Đây là cơ chế hữu hạn đứng sau thừa số `exp(∓D/2)`.
- **Nón sống sót mở dần.** Góc mở trung bình của nón khi còn ở ngoài tăng
  83,3° (n=12) → 95,3° (n=22), mode ở khoảng 90–120°; nón phía biên trung
  bình 145,1°. Hấp thụ tăng nhanh nhất quanh n≈10 (tăng ~0,037 mỗi 2 bước),
  trung vị thời gian hấp thụ Monte Carlo khoảng 64 bước.

## Chạy

```bash
python3 -m unittest discover -s tests -v   # 23 test
python3 -m benchmarks.bench                # 10 bảng benchmark
```

Test đối chiếu census DP với liệt kê brute-force bao lồi (monotone chain) cho
5 phân phối, kiểm bất biến tuyến tính, xác suất quay về/`D`, và Monte Carlo so
exact ở n nhỏ.

## Giới hạn

- Census exact chỉ tới n=22 cho bước chéo (672.916 trạng thái); phân phối
  nhánh 8 như king/knight nổ trạng thái nhanh hơn nhiều nên chỉ so ở n=12
  (knight không đưa vào bảng chính vì census n=12 đã có 2,7 triệu trạng thái).
- `D` cho phân phối tổng quát là ước lượng tổng riêng tới k=40 cộng đuôi giới
  hạn địa phương; chỉ diag/axis có chuỗi exact. Monte Carlo 4.000/2.000 lượt
  nên tỉ số ở n=16384 có sai số tương đối vài phần trăm.
- Chỉ chiều d=2, bước nhảy hỗ trợ hữu hạn trên lưới nguyên; không có phân phối
  liên tục (không nguyên tử thật) — phía "không nguyên tử" của abstract chỉ
  được chạm gián tiếp qua việc khối lượng biên thuần nửa mặt phẳng rất nhỏ.
- Chưa đọc toàn văn: công thức buồng sắp xếp siêu phẳng (Zaslavsky mở rộng)
  trong abstract chưa được mô phỏng.

## English summary

Exact DP census of where the origin sits relative to the convex hull of a
symmetric 2D random walk's visited positions (outside / boundary / interior),
compressing history into the angular cone of visited points. Inspired only by
the abstract of arXiv:2612.39201. Findings: convergence to the
`exp(-+D/2) log n / sqrt(pi n)` asymptotics is extremely slow (outside ratio
still 1.35 at n=22 exactly, ~1.24 at n=16384 by Monte Carlo); boundary mass
is 0.402 of non-absorbed at n=22 vs the 0.198 limit, and 91.8% of it comes
from revisiting the origin rather than supporting lines; axis/diagonal/
stretched/rook steps give identical counts by linear invariance; an atom at
zero inflates D and crushes both outside and interior probabilities.

## Giấy phép

MIT — xem `LICENSE`.
