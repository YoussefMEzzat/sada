"""Everything the interface says, in English and Arabic. Review text and agent answers are content and stay as they are."""
import runtime as rt

LANGUAGES = [("EN", "en"), ("العربية", "ar")]
DEFAULT_LANGUAGE = "en"


class Bi(str):
    """A message in both languages. As a plain string it is the Arabic one; tr() picks the language."""

    def __new__(cls, ar, en):
        text = super().__new__(cls, ar)
        text.en = str(getattr(en, "en", en))
        return text


def tr(text, lang):
    return text.en if lang == "en" and isinstance(text, Bi) else str(text)


def both(build):
    """build(lang) -> str, called once per language."""
    return Bi(build("ar"), build("en"))


ASPECT_EN = {"HOTEL": "Hotel overall", "ROOMS": "Rooms", "ROOMS_AMENITIES": "Room amenities", "FACILITIES": "Facilities",
             "SERVICE": "Service", "LOCATION": "Location", "FOOD_DRINKS": "Food & drinks", "CLEANLINESS": "Cleanliness",
             "PRICE": "Price"}
ASPECT = {a: Bi(rt.ASPECT_AR[a], ASPECT_EN[a]) for a in rt.ASPECTS}
POLARITY = {"positive": Bi("إيجابي", "Positive"), "negative": Bi("سلبي", "Negative"), "neutral": Bi("محايد", "Neutral"),
            "mixed": Bi("مختلط", "Mixed")}

APP_TITLE = "Sada — Arabic & English Customer Review Intelligence"
TEXT = {key: Bi(ar, en) for key, (ar, en) in {
    # header
    "header": (f"# {APP_TITLE}\n### صدى: ذكاء ريفيوهات العملاء بالعربي والإنجليزي\n"
               "اعرف عملاءك بيتكلموا عن إيه، ورأيهم فيه إيه، وتصلّح إيه الأول.",
               f"# {APP_TITLE}\n"
               "See what customers talk about, how they feel about it, and what to fix first."),
    "status_english_on": ("*العربي شغال لكل أنواع البيزنس. الإنجليزي شغال للمطاعم والكافيهات بس.*",
                          "*Arabic reviews: all business types. English reviews: restaurants and cafés only.*"),
    "status_english_off": ("*تحليل الريفيوهات العربي شغال. موديلات الإنجليزي مش متثبتة على الجهاز ده.*",
                           "*Arabic review analysis is live. The English models are not installed on this machine.*"),
    "cafe_off": (" *موديلات الكافيهات مش متثبتة على الجهاز ده.*", " *The café models are not installed on this machine.*"),
    # tab 1
    "tab_review": ("حلل ريفيو", "Analyze a review"),
    "review": ("الريفيو", "Review"),
    "analyze": ("حلل", "Analyze"),
    "aspects": ("الجوانب", "Aspects"),
    "write_review": ("اكتب ريفيو الأول.", "Enter a review first."),
    "not_arabic": ("النص ده مش مكتوب بحروف عربي. تحليل الإنجليزي والعربي بحروف إنجليزي لسه مش مدعوم.",
                   "This text is not in Arabic script. English, and Arabic written in Latin letters, are not supported yet."),
    "english_other_business": (
        "الإنجليزي شغال للمطاعم والكافيهات بس. لو الريفيو عن واحد منهم، اختاره من نوع البيزنس.",
        "English is supported for restaurants and cafés only. If this review is about one of them, choose it as the business type."),
    "franco_only": ("النص ده عربي بحروف إنجليزي، وده لسه مش مدعوم.",
                    "This looks like Arabic written in Latin letters, which is not supported yet."),
    "some_skipped": ("جمل اتسابت لأن لغتها مش مدعومة لنوع البيزنس ده: {n}.",
                     "Sentences skipped because their language is not supported for this business type: {n}."),
    "sentence": ("الجملة", "Sentence"), "aspect": ("الجانب", "Aspect"), "category": ("الفئة", "Category"),
    "polarity": ("الاتجاه", "Sentiment"), "confidence": ("الثقة", "Confidence"), "words": ("الكلمات", "Words"),
    "implicit": ("(ضمني)", "(implicit)"),
    # tab 2
    "tab_dashboard": ("لوحة تجريبية", "Demo dashboard"),
    "demo_data": ("بيانات العرض", "Demo data"),
    "demo_restaurants": ("ريفيوهات إنجليزي: {n} مطعم", "English reviews: {n} restaurants"),
    "demo_hotels": ("ريفيوهات عربي: {n} فندق", "Arabic reviews: {n} hotels"),
    "business_restaurants": ("المكان (بيانات العرض: {n} مطعم)", "Business (demo data: {n} restaurants)"),
    "business_hotels": ("المكان (بيانات العرض: {n} فندق)", "Business (demo data: {n} hotels)"),
    "demo_source": ("المصدر: ريفيوهات إنجليزي حقيقية من [PT-EN Zomato dataset](https://doi.org/10.17632/448d7kts3k.1) (Silva وآخرون، 2024، "
                    "رخصة [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). اخترنا منها {n} مطعم، وغيّرنا أسماء المطاعم، وأخفينا "
                    "أسماء الناس.",
                    "Source: real English reviews from the [PT-EN Zomato dataset](https://doi.org/10.17632/448d7kts3k.1) (Silva et al., 2024, "
                    "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). We selected {n} restaurants, replaced their names and hid "
                    "the names of people."),
    "show": ("اعرض", "Show"),
    "chart_title": ("{name} - {n} ريفيو", "{name} - {n} reviews"),
    "pct_positive": ("% إيجابي", "% positive"), "pct_negative": ("% سلبي", "% negative"),
    "priorities": ("ترتيب الأولويات (حجم × سلبية مع تصحيح العينات الصغيرة)",
                   "Priorities (volume × negativity, corrected for small samples)"),
    "priority": ("الأولوية", "Priority"), "priority_score": ("درجة الأولوية", "Priority score"),
    "small_sample": ("عينة صغيرة", "Small sample"), "yes": ("نعم", "yes"),
    "complaints_first": ("أكتر الشكاوى في الجانب الأول", "Top complaints about the first aspect"),
    "complaint": ("الشكوى", "Complaint"), "count": ("عدد المرات", "Count"), "review_id": ("رقم الريفيو", "Review ID"),
    "fix_first": ("أول حاجة تتصلح: {aspect}", "Fix first: {aspect}"),
    "examples": ("أمثلة من كلام العملاء:", "In customers' own words:"),
    # tab 3
    "tab_agent": ("اسأل الوكيل", "Ask the agent"),
    "question": ("سؤالك", "Your question"), "ask": ("اسأل", "Ask"),
    "question_hotels": ("ليه نزلاء فندق دار النعيم زعلانين وأصلح إيه الأول؟",
                        "Why are guests of Dar Al Naeem Hotel unhappy, and what should I fix first?"),
    "question_restaurants": ("ليه زباين Willow زعلانين وأصلح إيه الأول؟", "Why are customers of Willow unhappy, and what should I fix first?"),
    "trace": ("خطوات الوكلاء (trace)", "Agent steps (trace)"),
    "saved_title": ("### أمثلة محفوظة", "### Saved runs"),
    "saved_pick": ("اختار مثال محفوظ", "Pick a saved run"),
    "saved_name": ("مثال محفوظ {i}: {question}", "Saved run {i}: {question}"),
    "saved_banner": ("> 🗂️ **تشغيل محفوظ مسبقاً، مش تشغيل مباشر.**", "> 🗂️ **Saved run, not a live one.**"),
    "write_question": ("اكتب سؤال.", "Enter a question."),
    "no_llm": ("الوكلاء محتاجين كارت شاشة (GPU)، ومش شغالين مباشر هنا. اختار مثال محفوظ تحت.",
               "Live agents need a GPU, so they are off here. Pick a saved run below."),
    "agents_working": ("⏳ الوكلاء شغالين ...", "⏳ The agents are working ..."),
    "agent_error": ("حصل خطأ: {error}", "Something went wrong: {error}"),
    # tab 4
    "tab_upload": ("ارفع ريفيوهاتك", "Upload your reviews"),
    "upload_intro": ("ارفع ملف CSV أو XLSX فيه ريفيوهات عملائك، صف لكل ريفيو. العربي بيتحلل لكل أنواع البيزنس، "
                     "والإنجليزي للمطاعم والكافيهات بس. وبنقولك كام جملة اتسابت.",
                     "Upload a CSV or XLSX file with your customer reviews, one review per row. Arabic is "
                     "analyzed for all business types, English for restaurants and cafés only. Skipped sentences are counted."),
    "upload_limit": (" بنحلل أول {n} ريفيو صالح من الملف.", " The first {n} valid reviews in the file are analyzed."),
    "sample_file": ("معندكش ملف؟ [نزّل ملف التجربة](https://github.com/YoussefMEzzat/sada/blob/product/demo_en/sample_upload.csv).",
                    "No file at hand? [Download the sample file](https://github.com/YoussefMEzzat/sada/blob/product/demo_en/sample_upload.csv)."),
    "privacy": ("🔒 **الخصوصية:** الملف بيتحلل على الجهاز اللي شغال عليه البرنامج، في الذاكرة وملف مؤقت للجلسة دي بس. "
                "مش بنسجل الريفيوهات ولا بنحفظها، وبتتمسح لما تقفل الصفحة أو ترفع ملف جديد.",
                "🔒 **Privacy:** the file is processed on the machine running this app, in memory and in a temporary file "
                "for this session only. Reviews are never logged or saved, and are deleted when you close the page or "
                "upload another file."),
    "file": ("ملف الريفيوهات", "Reviews file"),
    "header_row": ("أول سطر فيه عناوين الأعمدة", "The first row contains column names"),
    "business_type": ("نوع البيزنس", "Business type"), "experimental": (" (تجريبي)", " (experimental)"),
    "experimental_arabic": (" (العربي تجريبي)", " (Arabic: experimental)"),
    "text_col": ("عمود نص الريفيو", "Review text column"),
    "entity_col": ("عمود اسم الفرع / المكان (اختياري)", "Branch / location column (optional)"),
    "rating_col": ("عمود التقييم (اختياري)", "Rating column (optional)"),
    "date_col": ("عمود التاريخ (اختياري)", "Date column (optional)"),
    "none": ("— مفيش —", "— none —"), "column_n": ("عمود {n}", "Column {n}"),
    "run": ("حلل الريفيوهات", "Analyze reviews"),
    "entity": ("الفرع / المكان", "Branch / location"),
    "complaints_top3": ("أكتر الشكاوى في أول 3 جوانب", "Top complaints about the first 3 aspects"),
    "example": ("مثال", "Example"), "row": ("رقم الصف", "Row"), "row_ref": ("صف {n}", "row {n}"),
    "no_text_column": ("⚠️ الملف اتقرا، بس مش لاقي عمود فيه ريفيوهات عربي أو إنجليزي. اختاره بنفسك.",
                       "⚠️ The file was read, but no column seems to contain Arabic or English reviews. Choose it yourself."),
    "english_file": (" أغلب الريفيوهات شكلها إنجليزي، والإنجليزي شغال للمطاعم والكافيهات بس: لو ده واحد منهم، اختاره من نوع البيزنس.",
                     " Most reviews look English, which is supported for restaurants and cafés only: if this is one of them, choose it as the "
                     "business type."),
    "file_read": ("✅ الملف اتقرا: {n} صف{note}. راجع الأعمدة ودوس \"حلل الريفيوهات\".",
                  "✅ File read: {n} rows{note}. Check the columns, then click \"Analyze reviews\"."),
    "cp1256": (" (الترميز cp1256؛ لو الكلام ظاهر غلط احفظ الملف UTF-8)",
               " (encoding cp1256; if the text looks wrong, save the file as UTF-8)"),
    "file_missing": ("الملف مش موجود. ارفعه تاني.", "The file is no longer there. Upload it again."),
    "upload_first": ("ارفع الملف الأول.", "Upload a file first."),
    "analyze_first": ("حلل الريفيوهات الأول.", "Analyze the reviews first."),
    "unexpected": ("حصل خطأ غير متوقع أثناء التحليل ({error}). جرّب تاني.",
                   "An unexpected error happened during the analysis ({error}). Try again."),
    "summary": ("✅ حللنا **{analysed}** ريفيو من {total} صف في {seconds} ثانية: {sentences} جملة و{opinions} رأي.",
                "✅ Analyzed **{analysed}** of {total} rows in {seconds} seconds: {sentences} sentences, {opinions} opinions."),
    "languages_analyzed": ("اللغات: {arabic} جملة عربي، {english} جملة إنجليزي.",
                           "Languages: {arabic} Arabic sentences, {english} English sentences."),
    "rows_skipped": ("صفوف اتسابت: ", "Rows skipped: "),
    "empty": ("فاضي", "empty"), "no_arabic": ("من غير نص نقدر نحلله", "without text we can analyze"), "duplicate": ("مكرر", "duplicate"),
    "over_limit": ("فوق الحد ({n})", "over the limit ({n})"),
    "placeholders": ("جمل زي \"لا يوجد\" اتسابت: {n}.", "Placeholder answers such as \"nothing\" skipped: {n}."),
    "languages_skipped": ("جمل اتسابت لأن لغتها مش مدعومة لنوع البيزنس ده: ",
                          "Sentences skipped because their language is not supported for this business type: "),
    "english": ("إنجليزي", "English"), "franco": ("عربي بحروف إنجليزي", "Arabic in Latin letters"),
    "comma": ("، ", ", "),
    "hidden": ("{n} رأي اتخفوا لأن الموديل حطهم في جوانب مش مناسبة لـ {business}: {aspects}.",
               "Opinions hidden because the model put them under aspects that do not fit this business type ({business}): "
               "{n} ({aspects})."),
    "no_negative": ("**الموديل ملقاش آراء سلبية هنا.**", "**The model found no negative opinions here.**"),
    "download": ("⬇️ نزّل النتايج CSV", "⬇️ Download results (CSV)"),
    # honesty notes
    "accuracy": ("> ⚠️ **دقة النظام:** الأرقام دي توقعات موديلات، مش تصنيف بشري. على اختبار SemEval-2016 الرسمي "
                 "(ريفيوهات فنادق): F1 = {f1} للنظام كله (الجانب + الاتجاه)، ودقة الاتجاه لوحده {acc}.",
                 "> ⚠️ **Accuracy:** these figures are model predictions, not human labels. On the official SemEval-2016 "
                 "Arabic test (hotel reviews): end-to-end F1 = {f1} (aspect + sentiment), sentiment accuracy alone = {acc}."),
    "accuracy_english": ("> ⚠️ **دقة الإنجليزي:** على اختبار SemEval-2016 الرسمي (ريفيوهات مطاعم): F1 = {f1} للنظام كله (الجانب + "
                         "الاتجاه)، ودقة الاتجاه لوحده {acc}. الآراء المحايدة ضعيفة (F1 = {neutral})، "
                         "وكمان الجمل اللي فيها مدح وشكوى مع بعض، والأسعار: سعر مكتوب من غير رأي، أو حتى \"السعر معقول\"، ممكن يتحسب شكوى.",
                         "> ⚠️ **English accuracy:** on the official SemEval-2016 English test (restaurant reviews): end-to-end F1 = {f1} "
                         "(aspect + sentiment), sentiment accuracy alone = {acc}. Weak spots: neutral opinions (F1 = {neutral}), "
                         "sentences that mix praise and complaints, and prices: a price that is only mentioned, or even called fair, can "
                         "count as a complaint."),
    "english_unmeasured": (" **موديلات الإنجليزي متدربة ومقاسة على ريفيوهات مطاعم، مش على النوع ده ({business})، فنتيجة الإنجليزي هنا تجريبية.**",
                           " **The English models were trained and tested on restaurant reviews, not on this business type ({business}), so "
                           "the English results here are experimental.**"),
    "accuracy_cafe": ("> ⚠️ **دقة الكافيهات (أرقام مبدئية):** على {n} ريفيو كافيهات منشورين مدخلوش في التدريب، الموديل جاب الجانب المكتوب "
                      "واتجاهه صح في {right} منهم (موديلات الفنادق: {before}). تصنيفات التدريب كتبها ذكاء اصطناعي، والاختبار النهائي على "
                      "جمل صنّفها ناس لسه ماتعملش. نقاط الضعف: الآراء المحايدة، والخدمة، والشكاوى (صح في {complaints} منها).",
                      "> ⚠️ **Café accuracy (early numbers):** on {n} public café reviews that were not used in training, the labeled aspect and "
                      "its sentiment were both right in {right} (hotel models: {before}). The training labels were written by an AI, and the "
                      "final test on sentences labeled by people is not done yet. Weak spots: neutral opinions, service, and complaints "
                      "({complaints} of them right)."),
    "unmeasured": (" **الموديلات العربي متدربة على ريفيوهات فنادق، ودقتها على النوع ده ({business}) لسه مش مقاسة، فالنتيجة دي "
                   "تجريبية:** راجع الأمثلة بنفسك قبل ما تاخد قرار.",
                   " **The Arabic models were trained on hotel reviews and have not been measured on this business type "
                   "({business}), so this result is experimental:** check the examples yourself before you decide anything."),
    "clinic": (" مفيش جوانب خاصة بشطارة الدكتور أو نتيجة العلاج أو الحجز أو وقت الانتظار، فالكلام عنهم ممكن يضيع أو "
               "يتحسب على جانب تاني. ويفضل تشيل أسماء المرضى وبياناتهم من الملف قبل ما ترفعه.",
               " There are no aspects for the doctor's skill, treatment results, booking or waiting time, so comments about "
               "them may be missed or counted under another aspect. Remove patient names and details before uploading."),
}.items()}


def t(key, lang, **values):
    """The text in one language; bilingual values are translated too."""
    return tr(TEXT[key], lang).format(**{k: tr(v, lang) for k, v in values.items()}) if values else tr(TEXT[key], lang)


def bi(key, **values):
    return both(lambda lang: t(key, lang, **values))
