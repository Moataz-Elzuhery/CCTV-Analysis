# Remas CCTV Analytics

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

نظام تحليل كاميرات المراقبة داخل الفروع (شغّال 24/7): اكتشاف الأشخاص (**YOLO26**)، تتبّع ثابت (**BoT-SORT + Re-ID**)، عدّ الزبائن داخل مناطق محددة (**Zone Counting**)، وفصل الموظفين عن الزبائن بمصنّف خفيف مع التصويت على الـ track (**YOLO-cls**).

---

## 1) التثبيت من أول `clone`
```powershell
git clone https://github.com/Moataz-Elzuhery/CCTV-Analysis.git
cd CCTV-Analysis

python -m venv .venv
.\.venv\Scripts\Activate.ps1      # ويندوز PowerShell  |  لينكس: source .venv/bin/activate

# 1) ثبّت PyTorch أولًا من https://pytorch.org (اختار CUDA على سيرفر الـ GPU)
# 2) ثبّت باقي المكتبات:
pip install -r requirements.txt

# 3) انسخ ملف الإعدادات:
copy .env.example .env            # لينكس: cp .env.example .env
```

---

## 2) الإعدادات الموصى بها في `.env`
الأولوية: **فلاج الـ CLI ← متغيرات البيئة ← `.env` ← الافتراضي في `src/config.py`**.
*(ملف `.env` متجاهل في git عشان باسوردات الكاميرات متترفعش أبدًا.)*

```env
CAMERA_CONFIG=configs/cameras/cam04.json # ملف مناطق الكاميرا (لكل كاميرا ملف JSON مستقل)
VIDEO_SOURCE=data/raw/test.mp4           # أو رابط RTSP بتاع الكاميرا
MODEL_PATH=models/yolo26m.pt             # yolo26s.pt أسرع للـ CPU | yolo26m.pt أدق للـ GPU
STAFF_CLASSIFIER_PATH=models/staff_cls.pt
IMAGE_SIZE=960
CONFIDENCE=0.20                          # يسمح لـ BoT-SORT باسترجاع الأشخاص المستخبية (track_low_thresh=0.1)
IOU=0.5
PROCESS_FPS=6                            # 6 فريم/ثانية = أسرع 4-5x وممتاز للـ 24/7
MIN_TRACK_SECONDS=0.5
STALL_TIMEOUT_S=15.0                     # إعادة اتصال تلقائية لو بث الـ RTSP علّق
```

---

## 3) أوامر التشغيل اليومية

### أ) تشغيل على فيديو مسجّل (معاينة أو بدون حفظ فيديو)
```powershell
# معاينة مباشرة على الشاشة (اضغط q للخروج)
python -m src.main --video data/raw/test.mp4 --show

# سريع بدون حفظ فيديو MP4 (يطلع CSV فقط)
python -m src.main --video data/raw/test.mp4 --output data/output/clip1.mp4 --no-video
```

### ب) الربط بكاميرات المحل (NVR / RTSP) والتشغيل 24/7
1. **هات رابط الـ RTSP من جهاز الـ NVR** (يفضّل عمل يوزر View-only بدل `admin`):
   * **Hikvision:** `rtsp://USER:PASS@NVR_IP:554/Streaming/Channels/401` (`401` كاميرا 4 عالية، `402` خفيفة)
   * **Dahua:** `rtsp://USER:PASS@NVR_IP:554/cam/realmonitor?channel=4&subtype=0` (`subtype=0` عالية، `1` خفيفة)
2. **اختبر الرابط في VLC أولًا:** `Media` ← `Open Network Stream` ← حط الرابط واتأكد إن الصورة شغالة.
3. **حط الرابط في `.env`** تحت `VIDEO_SOURCE=...`.
4. **جرّب دقيقتين معاينة للتأكد من حدود المناطق:**
   ```powershell
   python -m src.main --show --no-video
   ```
5. **شغّله 24/7 في وضع السيرفر (بدون نوافذ، بذاكرة محدودة، بكتابة CSV لحظية مع `append` لمنع مسح التاريخ، إعادة محاولة عند بداية التشغيل + stall watchdog، وTCP افتراضي للـ RTSP):**
   ```powershell
   python -m src.main --headless --camera-config configs/cameras/cam04.json
   ```

### المخرجات:
* `data/output/tracked_video.occupancy.csv` ← عدد الـ `customers` والـ `staff` كل ثانية مع عمود `timestamp` بوقت وتاريخ حقيقيين ISO-8601 وعمود `time_s` (بيتكتب لحظيًا مع `flush`).
* `data/output/tracked_video.events.csv` ← لحظات تغيّر العدد في كل منطقة مع `timestamp` حقيقي و`frame_index` و`time_s`.
* `data/output/tracked_video.dwell.csv` ← مدة بقاء/انتظار كل زبون في المحل (وفي منطقة الطابور `queue` عند ضبط `QUEUE_ZONE`).
* `data/output/tracked_video.crossings.csv` ← لحظات دخول/خروج الزبائن (يظهر تلقائيًا عند ضبط `ENTRY_LINE=x1,y1,x2,y2` في `.env`).
* `data/output/logs/remas.log` ← سجل التشغيل بتدوير تلقائي (حد أقصى ~60 MB، وباسورد الـ RTSP مخفي تلقائيًا `rtsp://***@IP`).

---

## 4) ضبط مناطق العدّ بالماوس (`pick_points`)
لو ركّبت كاميرا جديدة أو عايز تعدّل حدود `DEFAULT_CUSTOMER_ZONE` أو `DEFAULT_STAFF_ZONES` في `src/config.py`:
```powershell
python -m tools.pick_points --video data/raw/test.mp4 --frame 300
```
* اضغط بالماوس على نقاط المضلع، `u` تراجع، `Enter` للإنهاء، `Esc` للإلغاء.
* انسخ النقاط المطبوعة في `src/config.py`.

---

## 5) قياس الدقة (المرحلة 1 — `tools.evaluate`)
قبل وبعد أي تعديل في الموديل أو الإعدادات، قيس الدقة بالأرقام بدل التخمين:

```powershell
# 1) إنشاء ملف عدّ يدوي فارغ كل 5 ثواني + لقطات صور سهلة للعدّ:
python -m tools.evaluate template --video data/raw/test.mp4 --every 5 --out data/eval/clip1_gt.csv --snapshots

# 2) بعد ما تملأ الأرقام اليدوية في clip1_gt.csv وتشغّل النظام على نفس الفيديو:
python -m tools.evaluate compare --gt data/eval/clip1_gt.csv --pred data/output/clip1.occupancy.csv

# لمقارنة أكتر من مقطع مع بعض:
python -m tools.evaluate compare --gt data/eval/clip1_gt.csv data/eval/clip2_gt.csv --pred data/output/clip1.occupancy.csv data/output/clip2.occupancy.csv
```
*(يتجاهل أول ثانيتين تسخين تلقائيًا `--skip-warmup 2.0`؛ لو عايز تشمل `t=0.0s` أضف `--skip-warmup 0`.)*

### نتائج الـ Baseline على `clip1_gt.csv` (12 عينة بعد التسخين):
| المرحلة | المقياس | MAE | Bias | MaxErr | Within ±1 |
|---|---|---:|---:|---:|---:|
| **Baseline** (`UniformStaffClassifier` ألوان + مناطق) | `customers` | 0.83 | +0.50 | 2 | 75.0% |
| **Baseline** (`UniformStaffClassifier` ألوان + مناطق) | `staff` | 0.92 | -0.92 | 3 | 75.0% |
| **المرحلة 3** (`ModelStaffClassifier` / `staff_cls.pt`) | `customers` | **0.50** | **+0.00** | 2 | **91.7%** |
| **المرحلة 3** (`ModelStaffClassifier` / `staff_cls.pt`) | `staff` | **0.75** | **-0.42** | 2 | **91.7%** |
| **الكل (Total)** | `total` | 0.58 | -0.42 | 2 | 91.7% |

---

## 6) تدريب أو تحديث مصنّف الموظفين/الزبائن (المرحلة 3)
لو ظهر موظف جديد بزي مختلف أو عايز ترفع دقة `models/staff_cls.pt` على مقاطع جديدة:

```powershell
# 1) قص صور الأشخاص تلقائيًا في data/crops/staff/ و data/crops/customer/
python -m tools.extract_crops --video data/raw/new_clip.mp4 --out data/crops

# 2) افتح الفولدرين في الويندوز واسحب أي صورة غلط للفولدر الصح بالماوس

# 3) درّب المصنّف (يقسّم الداتا حسب الشخص track_id ويحفظ الأوزان في models/staff_cls.pt)
python -m tools.train_staff_classifier --data data/crops --out models/staff_cls.pt
```
*(تأكد إن `STAFF_CLASSIFIER_PATH=models/staff_cls.pt` موجودة في `.env`.)*

> **ملاحظة مهمة:** النسخة الحالية من `models/staff_cls.pt` مبنية على **`yolov8s-cls.pt`** ومتدرّبة بـ **Lighting Augmentation** على مقطعين من كاميرا 04 (`test.mp4` ليل + `test2.mp4` صبح — 304 صورة: 195 `customer` و109 `staff`). السكربت بيقسّم الداتا الآن إلى **train / val / test** حسب `track_id` (`--val-ratio 0.15 --test-ratio 0.15`). قبل الاعتماد على كاميرات أخرى، أضف مقاطع من تلك الكاميرات وأعد التدريب.

---

## 7) تقارير الأعمال اليومية وأوقات الذروة (المرحلة 5 — `tools.report`)
لتلخيص اليوم كله (أو كل 12 ساعة / كل ساعة) مع أوقات الذروة ومتوسط وأطول مدة انتظار:
```powershell
# تقرير يومي (24 ساعة) + جدول أوقات الذروة بالساعة:
python -m tools.report --occupancy data/output/tracked_video.occupancy.csv --out data/output/daily_report.csv

# تقرير كل شيفت (12 ساعة) يبدأ الساعة 8 صباحًا:
python -m tools.report --occupancy data/output/tracked_video.occupancy.csv --window 12h --shift-start-hour 8
```
*(يلتقط ملف `.dwell.csv` تلقائيًا بجانب ملف الـ occupancy لحساب متوسط وأطول مدة انتظار. لتفعيل منطقة الطابور عند الكاشير أضف `QUEUE_ZONE=x1,y1;x2,y2;...` في `.env`.)*

---

## 8) الـ Backend والـ Dashboard (المرحلة 6 — `FastAPI` + `PostgreSQL/SQLite`)
```powershell
# 1) تثبيت مكتبات الـ Backend (على السيرفر مع PostgreSQL أضف psycopg[binary])
pip install -r requirements-backend.txt

# 2) تحميل ملفات الـ CSV إلى قاعدة البيانات (آمن للتكرار بدون double-insert)
python -m src.backend.ingest --camera cam04 --occupancy data/output/tracked_video.occupancy.csv

# 3) تشغيل الـ API ولوحة التحكم العربية (RTL):
uvicorn src.backend.api:app --host 0.0.0.0 --port 8000
# افتح المتصفح على: http://localhost:8000
```
*(افتراضياً يستخدم SQLite في `data/output/remas.db` للتجربة السريعة؛ على السيرفر الخارجي ضع `DATABASE_URL=postgresql://...` في `.env`.)*

---

## 9) تشغيل أكتر من كاميرا وأكتر من فرع (Multi-Branch & Multi-Camera)
تقدر تدير كل الفروع والكاميرات من ملف واحد (`configs/fleet.json`) منسوخ من [`configs/fleet.example.json`](configs/fleet.example.json):

```powershell
# 1) معاينة الأوامر بدون تشغيل:
python -m src.multi_camera --fleet configs/fleet.example.json --dry-run

# 2) تشغيل كل الكاميرات المفعّلة في كل الفروع 24/7 (كل كاميرا في process مستقل):
python -m src.multi_camera --fleet configs/fleet.json --headless

# أو تشغيل فرع واحد فقط:
python -m src.multi_camera --fleet configs/fleet.json --branch mansoura --headless

# 3) سحب بيانات كل الفروع والكاميرات تلقائيًا لقاعدة البيانات:
python -m src.backend.ingest --fleet configs/fleet.json --watch --interval 5
```
* كل كاميرا بتتخزن في مسار مستقل `data/output/fleet/<branch>/<camera>/` وبتتربط في قاعدة البيانات والداشبورد بـ `(branch, camera)` عشان نفس أسماء الكاميرات في فروع مختلفة متتداخلش أبدًا.
* لوحة التحكم بتسمح بالفلترة حسب **الفرع** ثم **الكاميرا** أو عرض إجمالي الفرع / كل الفروع لحظيًا.

---

## 10) الاختبارات (تشتغل بدون GPU ولا موديل)
```powershell
python -m pytest
```

---

## 11) هيكل المشروع
```text
configs/
  botsort_cctv.yaml          BoT-SORT + Re-ID لكاميرا CCTV ثابتة (الافتراضي)
  bytetrack_cctv.yaml        ByteTrack بديل
  cameras/cam04.json         حدود مناطق كاميرا 04 (انسخه لأي كاميرا جديدة ومرّره بـ `--camera-config`)
src/
  config.py                  الإعدادات المركزية والمناطق (Settings)
  schemas.py                 هياكل البيانات (BoundingBox, TrackedPerson, ZoneCountEvent ...)
  video_reader.py            قراءة فيديو (مع grab() لتخطي الفريمات) أو RTSP في thread منفصل يحتفظ بآخر فريم مع إعادة اتصال تلقائي
  video_writer.py            كتابة الفيديو المرسوم
  csv_sinks.py               كتابة لحظية للـ CSV مع flush فوري وعمود timestamp حقيقي للـ 24/7
  logging_setup.py           تدوير تلقائي لملفات اللوج (RotatingFileHandler)
  detector.py                تحميل أوزان YOLO
  tracker.py                 تتبع الأشخاص (BoT-SORT / ByteTrack)
  track_filter.py            تصفية الـ IDs الشبحية القصيرة (TrackConfirmer)
  staff_classifier.py        تصنيف موظف/زبون (ModelStaffClassifier بتصويت track + مناطق الموظفين، و UniformStaffClassifier كبديل ألوان عند عدم وجود موديل)
  zones.py                   عدّ الزبائن داخل مناطق مضلّعة (لحظي + Peak)
  dwell.py                   حساب مدة بقاء/انتظار كل زبون في المحل والطابور (بذاكرة محدودة للـ 24/7)
  counter.py                 عدّ الدخول/الخروج بخط افتراضي (LineCounter — يُفعَّل عبر `ENTRY_LINE` في `.env`)
  visualizer.py              الرسم على الفريم
  pipeline.py                مسار التشغيل الكامل
  main.py                    نقطة التشغيل (CLI + --headless + SIGTERM/Ctrl+C)
tools/
  pick_points.py             اختيار نقاط المناطق بالماوس
  evaluate.py                توليد قوالب العدّ اليدوي وحساب MAE / Bias / Within ±1
  extract_crops.py           قص صور الأشخاص للفرز والتدريب
  train_staff_classifier.py  تدريب مصنّف staff/customer بتقسيم حسب الشخص
  extract_frames.py          استخراج فريمات كاملة مع pre-labeling اختياري
  report.py                  توليد تقارير يومية (24h) أو كل شيفت (12h) وأوقات الذروة بالساعة (آمنة مع DST + تقرأ crossings.csv)
tests/                       اختبارات شاملة (106+ اختبار)
```

---

## 12) خارطة الطريق (Roadmap)
- [x] **المرحلة 0:** تجميد وتنظيف ورفع على GitHub
- [x] **المرحلة 1:** أداة قياس الدقة (`tools/evaluate.py`) والـ Baseline
- [x] **المرحلة 3:** مصنّف صور الأشخاص المقصوصة (`staff_cls.pt`) + التصويت على الـ track
- [x] **المرحلة 4:** جاهزية 24/7 (RTSP reconnect، كتابة CSV لحظية، ذاكرة محدودة، لوج دوّار، `--headless`)
- [x] **المرحلة 5:** مقاييس الأعمال (الطابور عند الكاشير، مدة الانتظار، أوقات الذروة وتقرير يومي/12 ساعة، وكاميرا الباب)
- [x] **المرحلة 6:** Backend (`PostgreSQL/SQLite` + `FastAPI` + `Dashboard` عربي RTL)
- [ ] **المرحلة 7:** النشر والتشغيل (`Docker + GPU`، مراقبة وتنبيهات، وإعادة التدريب)

---

## 13) الرخصة وحقوق الملكية (License)
- كود هذا المشروع مرخّص تحت رخصة **[Apache License 2.0](LICENSE)** — `Copyright 2026 Moataz Elzuhery` (راجع ملف [NOTICE](NOTICE)).
- **المكتبات الخارجية:** التبعيات والموديلات الخارجية المستخدمة في التشغيل (مثل **Ultralytics YOLO** المرخّصة تحت **AGPL-3.0**) تظل خاضعة لرخصها الأصلية عند إعادة التوزيع أو الاستخدام التجاري.
