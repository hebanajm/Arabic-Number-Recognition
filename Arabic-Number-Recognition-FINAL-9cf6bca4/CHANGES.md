# What changed, per person

Read your own block only. Every item is one instruction you can act on.
Arabic first, then the same thing in English.

---

## Person 1 (data + shared preprocessing)

**١. المعالجة المشتركة `preprocessing/preprocess.py`**
الصورة بقت تتقص بنفس طريقة MADBase: أطول ضلع بيبقى ٢٠ بكسل والنسبة بين الطول والعرض بتفضل زي ما هي، وتتحط في نص مربع ٢٨×٢٨ أسود. وكمان: النقط الصغيرة اللي حوالين الرقم بتتشال قبل ما ناخد الـ bounding box (عشان نقطة شاذة متصغّرش الرقم)، واتجاه الحبر (أسود على أبيض ولا العكس) بقى بيتحدد من مين الأقل في الصورة مش من لون الحدود. القديم كان بيقلب الصورة لو الرقم لامس حدود القص، والموديل كان بيرجع رقم غلط من غير أي error.
1. Shared `preprocessing/preprocess.py` now normalises like MADBase: longest ink side = 20 px, aspect ratio kept, pasted centred on a black 28x28 canvas. Speckle components smaller than 10% of the largest are dropped before the bounding box is taken, and ink polarity is decided by which side of the Otsu split is the minority, not by the crop border brightness. The old version inverted the image when the digit touched the crop border, and the model then returned a wrong digit with no error.

**٢. الصور المكررة والـ splits**
٩٧١ صورة من ٦٠٠٠ في الـ validation كانت مكررة حرفياً من الـ train. `scripts/build_dataset.py` بقى بيشيل المكرر بالـ hash ويكتب `data/splits/train.csv,val.csv,test.csv`. الـ test الرسمي (١٠٠٠٠) سايبه زي ما هو عشان الأرقام تفضل قابلة للمقارنة مع أي حد تاني.
2. 971 of 6,000 validation images were pixel-identical to training images. `scripts/build_dataset.py` now de-duplicates by hash and writes `data/splits/{train,val,test}.csv`. The official 10,000-image test set is left untouched so numbers stay comparable.

**٣. الـ app**
`app/app.py` اتعمل (Streamlit): رفع صورة، الصورة بعد المعالجة، الـ crops، كل رقم متوقع، الرقم النهائي، وقائمة تختار منها الموديل. بينادي `predict_number(image, predictor)` بتاعة Person 2 زي ما هي.
3. `app/app.py` exists (Streamlit): upload, processed image, digit crops, per-digit predictions, final number, model dropdown. It calls Person 2's `predict_number(image, predictor)` unchanged.

**٤. الـ README والـ requirements**
`README.md` و`requirements.txt` موجودين: مصدر الداتا، خريطة الفولدرات، التثبيت، إعادة بناء `final_dataset.npz`، التدريب، تشغيل الـ app، وقاعدة إن الـ test بيتلمس مرة واحدة في الآخر.
4. `README.md` and `requirements.txt` are there: dataset source, folder map, install, rebuild `final_dataset.npz`, train, run the app, and the rule that the test set is touched once at the end.

**٥. المتطوعين**
مطلوب ٢–٣ متطوعين غيرك (الأسايمنت بيقول "a few students or volunteers"). المانيفست فيه ٤ صفوف، ٣ منهم فاضيين.
5. Still needed: 2-3 volunteers besides you. The manifest lists four writers, three are empty.

---

## Person 2 (segmentation)

**١. تقسيم الرقم الواحد**
`vision/segmentation.py`: أي تقسيم بقى لازم النصين الاتنين شكلهم رقم فعلاً (`looks_like_digit`)، ومفيش صناديق فاضية بتوصل للموديل. عندك في الكود: `max_aspect` بقت ١.٣ مش ٠.٩٥، و`valley_ratio` ٠.٢٥، ومفيش أكتر من تقسيمين. على ورقة Heba: قبل ٦ تقسيمات غلط (الـ ٥ الواحدة كانت بتتقسم نصين)، بعد صفر.
1. `vision/segmentation.py`: a split now requires both halves to look like digits (`looks_like_digit`), and no empty box can reach the classifier. `max_aspect` is 1.30 instead of 0.95, `valley_ratio` 0.25, at most two splits per box. On Heba's sheet: 6 wrong splits before, 0 after.

**٢. الصفر الصغير كان بيختفي**
ده أخطر باج: `find_boxes` كان بيرمي أي حاجة أقصر من ١.٥٪ من طول الصورة (١٨ بكسل على صورة ١٢٠٠). الصفر بتاعها نقطة ١٥–١٨ بكسل، فكل صفر كان بيتشال من الرقم من غير أي error. الحد بقى نسبة من طول الرقم نفسه مش من الصورة، وكمان بقى بيرمي حدود الورقة.
2. The worst bug: `find_boxes` dropped anything shorter than 1.5% of the image's longest side (18 px on a 1200 px photo). Her zero is a 15-18 px dot, so every zero silently disappeared from the number. The threshold is now relative to the digit height measured in the same image, and page-edge lines are rejected.

**٣. الـ deskew**
شغال افتراضي في `segment_number` و`predict_number`. الميل بقى بيتقاس من خط مراكز الصناديق (`estimate_skew_from_boxes`) مش من مستطيل حول كل الحبر — القديم كان بيرجع ٠ درجة على ميل حقيقي. على ورقتها: ٢.٨ درجة اتصلحت.
3. Deskew is on by default in `segment_number` and `predict_number`. Skew is measured from the line of box centres (`estimate_skew_from_boxes`), not from a min-area rectangle around all the ink, which reported 0 degrees on a really tilted line. On her sheet it corrects 2.8 degrees.

**٤. صف واحد من الأرقام = صف واحد في الترتيب**
`order_boxes` بقى بيقطع الصفوف على فراغ في المراكز الرأسية (sequential cluster) بدل المقارنة بمتوسط متحرك. قبل: ٧ صفوف لـ ٦ أسطر. بعد: ٦.
4. `order_boxes` cuts rows on a gap in vertical centres (sequential clustering) instead of comparing against a running mean. Before: 7 rows for 6 lines. After: 6.

**٥. الـ preprocess المتكرر**
`vision/preprocess.py` بتاعك اتشال. فيه نسخة واحدة بس في `preprocessing/preprocess.py` والاتنين بيستخدموها. نسختين = موديلين مختلفين زي اللي حصل في Person 3.
5. Your `vision/preprocess.py` copy is gone. There is one shared `preprocessing/preprocess.py` and both modules import it. Two copies means two different models, which is what happened to Person 3.

**٦. الـ evaluator**
`evaluate.py` بيرفض يشتغل من غير ملف split (كان بيعمل split من دماغه).
6. `evaluate.py` refuses to run without a split file (it used to invent one).

---

## Person 3 (custom CNN)

**١. `transforms_custom.py` سطر ٢٠**
القسمة على ٢٥٥ بتحصل مرة واحدة. لو الصورة داخلة ٠–١ فمفيش قسمة تانية، وإلا الموديل بيشوف صورة سودا.
1. The `/255` happens exactly once. If the input is already 0-1, do not divide again, or the model sees a black image.

**٢. نسختين من `transforms_custom.py`**
واحدة بس تفضل، والتانية تتشال. النسختين كانوا بيدوا ٩٧.٢٪ و٩٦.٦٪.
2. Keep one copy of `transforms_custom.py`. The two copies scored 97.2% and 96.6%.

**٣. الـ training curve**
الأسايمنت طالبها: ارسم loss و accuracy للـ train والـ validation في نفس الشكل.
3. The assignment asks for it: plot train and validation loss and accuracy.

**٤. مسار الـ checkpoint**
خليه يتحسب من مكان الملف (`os.path.dirname(__file__)`) مش من فولدر الشغل، عشان يشتغل من أي مكان.
4. Build the checkpoint path from the file location (`os.path.dirname(__file__)`), not the working directory.

**٥. `final_dataset.npz`**
حطه في الريبو (أو لينك في الـ README) عشان حد يقدر يعيد رقمك الأصلي ٩٩.٣٦٪ والرقم الحالي ٩٩.٢٧٪.
5. Put `final_dataset.npz` in the repo (or link it in the README) so both your original 99.36% and the current 99.27% can be reproduced.

**٦. اختيار الموديل**
التقرير لازم يقول صريح إن `no_aug` كان أعلى في الـ validation وبرضو اتختار غيره لأنه أحسن على خط اليد. من غير الجملة دي الشكل يبقى تناقض.
6. The report must say plainly that `no_aug` scored higher on validation and was still not chosen because it is better on handwriting. Without that sentence it reads as a contradiction.

---

## Person 4 (transfer learning)

**١. المدخلات**
ResNet18 بـ 3×224×224 مع ImageNet normalization، والتحويل ده جوه الـ transform بتاعك، مش في الـ preprocess المشترك.
1. ResNet18 at 3x224x224 with ImageNet normalisation, and that transform lives in your own transform, not in the shared preprocess.

**٢. نفس التقييم**
نفس `evaluate_digits.py` ونفس ملف الـ test بالظبط زي Person 3.
2. Same `evaluate_digits.py` and the exact same test split file as Person 3.

**٣. وقت التدريب**
على نفس الجهاز بتاع Person 3، وإلا مقارنة الوقت ملوش معنى.
3. Measure training time on Person 3's machine, or the time comparison means nothing.

**٤. حجم الموديل**
اقرا الـ weights كـ `state_dict` عادي في الحالتين.
4. Load the weights as a plain `state_dict` for both models so the size comparison is fair.
