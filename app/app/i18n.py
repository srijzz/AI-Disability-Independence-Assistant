"""Localization catalog for English (en), Telugu (te), and Hindi (hi)."""

from __future__ import annotations

from typing import Dict

LANGUAGE_ALIASES: Dict[str, str] = {
    "en": "en",
    "eng": "en",
    "english": "en",
    "ఇంగ్లీష్": "en",
    "ఆంగ్లం": "en",
    "इंग्लिश": "en",
    "अंग्रेजी": "en",
    "अंग्रेज़ी": "en",
    "te": "te",
    "tel": "te",
    "telugu": "te",
    "తెలుగు": "te",
    "तेलुगु": "te",
    "तेलुगू": "te",
    "hi": "hi",
    "hin": "hi",
    "hindi": "hi",
    "హిందీ": "hi",
    "हिन्दी": "hi",
    "हिंदी": "hi",
}

MESSAGES: Dict[str, Dict[str, str]] = {
    "en": {
        "welcome": (
            "Welcome to AI Disability Independence Assistant. "
            "I am running offline and ready for your voice commands."
        ),
        "ready": "Listening for commands. Say help for options.",
        "lang_switched": "Language switched to English.",
        "detection_started": "Object detection started. I will tell you what I see.",
        "detection_stopped": "Object detection stopped.",
        "detection_already_on": "Object detection is already running.",
        "detection_already_off": "Object detection is not running.",
        "camera_unavailable": "Camera is unavailable. Please check your laptop webcam.",
        "model_missing": "Object detection model file is missing. Run scripts/download_models.py while online once.",
        "stt_model_missing": "Offline speech model is missing. Run scripts/download_models.py while online once.",
        "nothing_detected": "I do not see any objects clearly right now.",
        "scene_prefix": "I see: {items}.",
        "object_cue": "{label}, {direction}, {proximity}",
        "dir_left": "on your left",
        "dir_center": "ahead",
        "dir_right": "on your right",
        "prox_near": "very close",
        "prox_mid": "nearby",
        "prox_far": "further away",
        "time_now": "The time is {time}.",
        "date_today": "Today is {date}.",
        "help_commands": (
            "You can say: start detection, stop detection, what do you see, "
            "switch to Telugu, switch to Hindi, switch to English, "
            "repeat, time, emergency help, or exit."
        ),
        "unknown_command": "Sorry, I did not understand. Please try again or say help.",
        "nothing_to_repeat": "There is nothing to repeat yet.",
        "emergency_countdown": (
            "Emergency alert triggered. Sending offline alert and sounding alarm "
            "in {seconds} seconds. Say cancel to stop."
        ),
        "emergency_cancelled": "Emergency alert cancelled.",
        "emergency_active": (
            "Emergency! Assistance needed! "
            "Call {number} immediately. Alert logged offline."
        ),
        "emergency_medical": "Medical note: {notes}.",
        "emergency_contact_info": "Primary contact: {name}, phone {phone}.",
        "emergency_not_active": "No emergency alert is active.",
        "status_msg": (
            "System ready offline. Language is English. "
            "Object detection is {det_state}."
        ),
        "state_on": "running",
        "state_off": "stopped",
        "goodbye": "Goodbye. Stay safe.",
        "offline_notice": "Running offline. Local emergency alarm and log are active.",
    },
    "te": {
        "welcome": (
            "ఏఐ డిసబిలిటీ ఇండిపెండెన్స్ అసిస్టెంట్‌కు స్వాగతం. "
            "నేను ఆఫ్‌లైన్‌లో పనిచేస్తున్నాను. మీ వాయిస్ కమాండ్‌కు సిద్ధంగా ఉన్నాను."
        ),
        "ready": "కమాండ్స్ కోసం వింటున్నాను. సహాయం కోసం హెల్ప్ అని చెప్పండి.",
        "lang_switched": "భాష తెలుగుకు మార్చబడింది.",
        "detection_started": "వస్తువుల గుర్తింపు మొదలైంది. కనిపించే వస్తువులను నేను చెప్తాను.",
        "detection_stopped": "వస్తువుల గుర్తింపు ఆపబడింది.",
        "detection_already_on": "వస్తువుల గుర్తింపు ఇప్పటికే నడుస్తోంది.",
        "detection_already_off": "వస్తువుల గుర్తింపు ఇప్పుడు నడవడం లేదు.",
        "camera_unavailable": "కెమెరా అందుబాటులో లేదు. దయచేసి మీ ల్యాప్‌టాప్ కెమెరాను తనిఖీ చేయండి.",
        "model_missing": "ఆబ్జెక్ట్ డిటెక్షన్ మోడల్ ఫైల్ లేదు. ఒకసారి ఇంటర్నెట్ ఉన్నప్పుడు మోడళ్లను డౌన్‌లోడ్ చేయండి.",
        "stt_model_missing": "ఆఫ్‌లైన్ స్పీచ్ మోడల్ లేదు. ఒకసారి ఇంటర్నెట్ ఉన్నప్పుడు మోడళ్లను డౌన్‌లోడ్ చేయండి.",
        "nothing_detected": "ప్రస్తుతం నాకు ఏ వస్తువు స్పష్టంగా కనిపించడం లేదు.",
        "scene_prefix": "నాకు కనిపిస్తున్నవి: {items}.",
        "object_cue": "{label}, {direction}, {proximity}",
        "dir_left": "ఎడమవైపు",
        "dir_center": "ముందు",
        "dir_right": "కుడివైపు",
        "prox_near": "చాలా దగ్గరగా",
        "prox_mid": "దగ్గరలో",
        "prox_far": "దూరంగా",
        "time_now": "ఇప్పుడు సమయం {time}.",
        "date_today": "ఈరోజు తేదీ {date}.",
        "help_commands": (
            "మీరు చెప్పవచ్చు: డిటెక్షన్ ప్రారంభించు, డిటెక్షన్ ఆపు, ముందు ఏముంది, "
            "ఇంగ్లీష్ మార్చు, హిందీ మార్చు, మళ్ళీ చెప్పు, సమయం, అత్యవసర సహాయం, లేదా నిష్క్రమించు."
        ),
        "unknown_command": "క్షమించండి, నాకు అర్థం కాలేదు. మళ్ళీ ప్రయత్నించండి లేదా హెల్ప్ అని చెప్పండి.",
        "nothing_to_repeat": "మళ్ళీ చెప్పడానికి ఇంకేమీ లేదు.",
        "emergency_countdown": (
            "అత్యవసర హెచ్చరిక ప్రారంభమైంది. {seconds} సెకన్లలో అలారం మోగుతుంది. "
            "ఆపడానికి రద్దు అని చెప్పండి."
        ),
        "emergency_cancelled": "అత్యవసర హెచ్చరిక రద్దు చేయబడింది.",
        "emergency_active": (
            "అత్యవసర పరిస్థితి! సహాయం కావాలి! "
            "వెంటనే {number} కు కాల్ చేయండి. వివరాలు ఆఫ్‌లైన్‌లో సేవ్ చేయబడ్డాయి."
        ),
        "emergency_medical": "వైద్య సమాచారం: {notes}.",
        "emergency_contact_info": "ముఖ్య సంప్రదింపు: {name}, ఫోన్ {phone}.",
        "emergency_not_active": "ప్రస్తుతం ఏ అత్యవసర హెచ్చరిక లేదు.",
        "status_msg": (
            "సిస్టమ్ ఆఫ్‌లైన్‌లో సిద్ధంగా ఉంది. భాష తెలుగు. "
            "వస్తువుల గుర్తింపు {det_state}."
        ),
        "state_on": "నడుస్తోంది",
        "state_off": "ఆగి ఉంది",
        "goodbye": "వీడ్కోలు. సురక్షితంగా ఉండండి.",
        "offline_notice": "ఆఫ్‌లైన్‌లో పనిచేస్తోంది. స్థానిక అలారం మరియు లాగ్ సిద్ధంగా ఉన్నాయి.",
    },
    "hi": {
        "welcome": (
            "एआई डिसेबिलिटी इंडिपेंडेंस असिस्टेंट में आपका स्वागत है। "
            "मैं ऑफलाइन काम कर रहा हूँ और आपके वॉयस कमांड के लिए तैयार हूँ।"
        ),
        "ready": "मैं आदेश सुन रहा हूँ। विकल्प जानने के लिए हेल्प कहें।",
        "lang_switched": "भाषा हिंदी में बदल दी गई है।",
        "detection_started": "ऑब्जेक्ट डिटेक्शन शुरू हो गया है। जो दिखेगा मैं बताऊँगा।",
        "detection_stopped": "ऑब्जेक्ट डिटेक्शन बंद कर दिया गया है।",
        "detection_already_on": "ऑब्जेक्ट डिटेक्शन पहले से चल रहा है।",
        "detection_already_off": "ऑब्जेक्ट डिटेक्शन अभी बंद है।",
        "camera_unavailable": "कैमरा उपलब्ध नहीं है। कृपया लैपटॉप का कैमरा जाँचें।",
        "model_missing": "ऑब्जेक्ट डिटेक्शन मॉडल फ़ाइल नहीं मिली। कृपया एक बार मॉडल डाउनलोड करें।",
        "stt_model_missing": "ऑफलाइन स्पीच मॉडल नहीं मिला। कृपया एक बार मॉडल डाउनलोड करें।",
        "nothing_detected": "अभी कोई वस्तु साफ़ दिखाई नहीं दे रही है।",
        "scene_prefix": "मुझे दिखाई दे रहा है: {items}।",
        "object_cue": "{label}, {direction}, {proximity}",
        "dir_left": "बाईं ओर",
        "dir_center": "आगे",
        "dir_right": "दाईं ओर",
        "prox_near": "बहुत पास",
        "prox_mid": "पास",
        "prox_far": "दूर",
        "time_now": "अभी समय {time} है।",
        "date_today": "आज की तारीख {date} है।",
        "help_commands": (
            "आप कह सकते हैं: डिटेक्शन शुरू करो, डिटेक्शन बंद करो, सामने क्या है, "
            "तेलुगु में बोलो, इंग्लिश में बोलो, दोहराओ, समय बताओ, मदद, या बंद करो।"
        ),
        "unknown_command": "माफ़ कीजिए, मैं समझ नहीं पाया। कृपया दोबारा कहें या हेल्प बोलें।",
        "nothing_to_repeat": "दोहराने के लिए अभी कुछ नहीं है।",
        "emergency_countdown": (
            "आपातकालीन अलर्ट शुरू हो गया है। {seconds} सेकंड में अलार्म बजेगा। "
            "रोकने के लिए रद्द कहें।"
        ),
        "emergency_cancelled": "आपातकालीन अलर्ट रद्द कर दिया गया है।",
        "emergency_active": (
            "आपातकाल! तुरंत मदद चाहिए! "
            "तुरंत {number} पर कॉल करें। अलर्ट ऑफलाइन सेव हो गया है।"
        ),
        "emergency_medical": "चिकित्सा जानकारी: {notes}।",
        "emergency_contact_info": "मुख्य संपर्क: {name}, फ़ोन {phone}।",
        "emergency_not_active": "अभी कोई आपातकालीन अलर्ट सक्रिय नहीं है।",
        "status_msg": (
            "सिस्टम ऑफलाइन तैयार है। भाषा हिंदी है। "
            "ऑब्जेक्ट डिटेक्शन {det_state}।"
        ),
        "state_on": "चल रहा है",
        "state_off": "बंद है",
        "goodbye": "अलविदा। सुरक्षित रहें।",
        "offline_notice": "ऑफलाइन मोड सक्रिय है। स्थानीय अलार्म और लॉग तैयार हैं।",
    },
}

# All 80 standard COCO classes mapped to Telugu and Hindi labels.
COCO_LABELS_TE: Dict[str, str] = {
    "person": "వ్యక్తి",
    "bicycle": "సైకిల్",
    "car": "కారు",
    "motorcycle": "మోటార్ సైకిల్",
    "airplane": "విమానం",
    "bus": "బస్సు",
    "train": "రైలు",
    "truck": "ట్రక్కు",
    "boat": "పడవ",
    "traffic light": "ట్రాఫిక్ లైట్",
    "fire hydrant": "ఫైర్ హైడ్రెంట్",
    "stop sign": "స్టాప్ సైన్",
    "parking meter": "పార్కింగ్ మీటర్",
    "bench": "బెంచీ",
    "bird": "పక్షి",
    "cat": "పిల్లి",
    "dog": "కుక్క",
    "horse": "గుర్రం",
    "sheep": "గొర్రె",
    "cow": "ఆవు",
    "elephant": "ఏనుగు",
    "bear": "ఎలుగుబంటి",
    "zebra": "జీబ్రా",
    "giraffe": "జిరాఫీ",
    "backpack": "బ్యాక్ ప్యాక్",
    "umbrella": "గొడుగు",
    "handbag": "హ్యాండ్ బ్యాగ్",
    "tie": "టై",
    "suitcase": "సూట్ కేస్",
    "frisbee": "ఫ్రిస్బీ",
    "skis": "స్కీస్",
    "snowboard": "స్నోబోర్డ్",
    "sports ball": "బంతి",
    "kite": "గాలిపటం",
    "baseball bat": "బ్యాట్",
    "baseball glove": "గ్లౌజ్",
    "skateboard": "స్కేట్ బోర్డ్",
    "surfboard": "సర్ఫ్ బోర్డ్",
    "tennis racket": "టెన్నిస్ రాకెట్",
    "bottle": "బాటిల్",
    "wine glass": "గ్లాసు",
    "cup": "కప్పు",
    "fork": "ఫోర్క్",
    "knife": "కత్తి",
    "spoon": "చెంచా",
    "bowl": "గిన్నె",
    "banana": "అరటిపండు",
    "apple": "ఆపిల్",
    "sandwich": "శాండ్‌విచ్",
    "orange": "నారింజ",
    "broccoli": "బ్రోకలీ",
    "carrot": "క్యారెట్",
    "hot dog": "హాట్ డాగ్",
    "pizza": "పిజ్జా",
    "donut": "డోనట్",
    "cake": "కేక్",
    "chair": "కుర్చీ",
    "couch": "సోఫా",
    "potted plant": "మొక్క",
    "bed": "మంచం",
    "dining table": "టేబుల్",
    "toilet": "టాయిలెట్",
    "tv": "టీవీ",
    "laptop": "ల్యాప్‌టాప్",
    "mouse": "మౌస్",
    "remote": "రిమోట్",
    "keyboard": "కీబోర్డ్",
    "cell phone": "మొబైల్ ఫోన్",
    "microwave": "మైక్రోవేవ్",
    "oven": "ఓవెన్",
    "toaster": "టోస్టర్",
    "sink": "సింక్",
    "refrigerator": "ఫ్రిజ్",
    "book": "పుస్తకం",
    "clock": "గడియారం",
    "vase": "ఫ్లవర్ వాజ్",
    "scissors": "కత్తెర",
    "teddy bear": "టెడ్డీ బేర్",
    "hair drier": "హెయిర్ డ్రయ్యర్",
    "toothbrush": "టూత్ బ్రష్",
}

COCO_LABELS_HI: Dict[str, str] = {
    "person": "व्यक्ति",
    "bicycle": "साइकिल",
    "car": "कार",
    "motorcycle": "मोटरसाइकिल",
    "airplane": "हवाई जहाज़",
    "bus": "बस",
    "train": "ट्रेन",
    "truck": "ट्रक",
    "boat": "नाव",
    "traffic light": "ट्रैफ़िक लाइट",
    "fire hydrant": "फ़ायर हाइड्रेंट",
    "stop sign": "स्टॉप साइन",
    "parking meter": "पार्किंग मीटर",
    "bench": "बेंच",
    "bird": "पक्षी",
    "cat": "बिल्ली",
    "dog": "कुत्ता",
    "horse": "घोड़ा",
    "sheep": "भेड़",
    "cow": "गाय",
    "elephant": "हाथी",
    "bear": "भालू",
    "zebra": "ज़ेबरा",
    "giraffe": "जिराफ़",
    "backpack": "बैग",
    "umbrella": "छाता",
    "handbag": "हैंडबैग",
    "tie": "टाई",
    "suitcase": "सूटकेस",
    "frisbee": "फ़्रिस्बी",
    "skis": "स्की",
    "snowboard": "स्नोबोर्ड",
    "sports ball": "गेंद",
    "kite": "पतंग",
    "baseball bat": "बल्ला",
    "baseball glove": "दस्ताना",
    "skateboard": "स्केटबोर्ड",
    "surfboard": "सर्फ़बोर्ड",
    "tennis racket": "टेनिस रैकेट",
    "bottle": "बोतल",
    "wine glass": "गिलास",
    "cup": "कप",
    "fork": "काँटा",
    "knife": "चाकू",
    "spoon": "चम्मच",
    "bowl": "कटोरा",
    "banana": "केला",
    "apple": "सेब",
    "sandwich": "सैंडविच",
    "orange": "संतरा",
    "broccoli": "ब्रोकली",
    "carrot": "गाजर",
    "hot dog": "हॉट डॉग",
    "pizza": "पिज़्ज़ा",
    "donut": "डोनट",
    "cake": "केक",
    "chair": "कुर्सी",
    "couch": "सोफ़ा",
    "potted plant": "गमला",
    "bed": "बिस्तर",
    "dining table": "मेज़",
    "toilet": "शौचालय",
    "tv": "टीवी",
    "laptop": "लैपटॉप",
    "mouse": "माउस",
    "remote": "रिमोट",
    "keyboard": "कीबोर्ड",
    "cell phone": "मोबाइल फ़ोन",
    "microwave": "माइक्रोवेव",
    "oven": "ओवन",
    "toaster": "टोस्टर",
    "sink": "सिंक",
    "refrigerator": "फ़्रिज",
    "book": "किताब",
    "clock": "घड़ी",
    "vase": "फूलदान",
    "scissors": "कैंची",
    "teddy bear": "टेडी बियर",
    "hair drier": "हेयर ड्रायर",
    "toothbrush": "टूथब्रश",
}


def normalize_language(value: str | None) -> str:
    """Normalize a language code or spoken name to 'en', 'te', or 'hi'."""
    if not value:
        return "en"
    key = value.strip().lower()
    return LANGUAGE_ALIASES.get(key, "en")


def get_text(lang: str, key: str, **kwargs: object) -> str:
    """Return a localized template formatted with kwargs."""
    code = lang if lang in MESSAGES else "en"
    template = MESSAGES[code].get(key) or MESSAGES["en"].get(key, key)
    return template.format(**kwargs) if kwargs else template


def translate_label(label: str, lang: str) -> str:
    """Translate a COCO object class name into English, Telugu, or Hindi."""
    norm = label.strip().lower()
    if lang == "te":
        return COCO_LABELS_TE.get(norm, norm)
    if lang == "hi":
        return COCO_LABELS_HI.get(norm, norm)
    return norm
