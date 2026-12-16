"""Display names for the 309 word classes of the word-level ISL dataset
(GiaKietCP/Indian-Sign-Language): English aliases come from the folder name,
Vietnamese ones are listed here ('|' separates alternatives, first is shown)."""

from __future__ import annotations

import re

VI = {
    "Actor": "diễn viên", "Adult": "người lớn", "Afternoon": "buổi chiều", "Alright": "ổn|được rồi",
    "Animal": "động vật|con vật", "Artist": "nghệ sĩ|họa sĩ", "Attack": "tấn công", "Author": "tác giả",
    "Baby": "em bé", "Bag": "túi|cặp", "Ball": "quả bóng|bóng", "Bank": "ngân hàng", "Bathroom": "phòng tắm",
    "Bear": "con gấu|gấu", "Beautiful": "đẹp", "Bed": "giường", "Bedroom": "phòng ngủ", "Bicycle": "xe đạp",
    "Bill": "hóa đơn", "Bird": "con chim|chim", "Black": "màu đen|đen", "Blind": "mù|khiếm thị",
    "Blue": "màu xanh dương|xanh dương", "Boat": "thuyền", "Book": "quyển sách|sách", "Box": "cái hộp|hộp",
    "Boy": "con trai|cậu bé", "Break": "làm vỡ|vỡ", "Brinjal": "cà tím", "Brother": "anh trai|em trai|anh em trai",
    "Brown": "màu nâu|nâu", "Budget": "ngân sách", "Bus": "xe buýt", "Busy": "bận|bận rộn",
    "Cabbage": "bắp cải", "Camera": "máy ảnh", "Car": "ô tô|xe hơi", "Card": "thẻ", "Carrot": "cà rốt",
    "Cat": "con mèo|mèo", "Cauliflower": "súp lơ|bông cải", "Cell_phone": "điện thoại di động|di động",
    "Chair": "cái ghế|ghế", "Child": "trẻ em|đứa trẻ", "Chilli": "ớt", "City": "thành phố", "Clock": "đồng hồ",
    "Close": "đóng", "Clothing": "quần áo", "Colour": "màu sắc|màu", "Come": "đến|tới|lại đây",
    "Computer": "máy tính", "Cook": "nấu ăn|nấu", "Court": "tòa án", "Cow": "con bò|bò", "Crocodile": "cá sấu",
    "Crowd": "đám đông", "Cry": "khóc", "Cucumber": "dưa chuột|dưa leo", "Daughter": "con gái",
    "Deaf": "điếc|khiếm thính", "Death": "cái chết", "Deer": "con nai|nai|hươu", "Doctor": "bác sĩ",
    "Dog": "con chó|chó", "Door": "cửa|cánh cửa", "Dream": "giấc mơ|mơ", "Dress": "váy đầm|đầm",
    "Drink": "uống|đồ uống", "Election": "bầu cử", "Elephant": "con voi|voi", "Energy": "năng lượng",
    "Evening": "buổi tối", "Exam": "kỳ thi|thi", "Exercise": "tập thể dục|bài tập", "Fall": "ngã|rơi",
    "Family": "gia đình", "Fan": "quạt", "Father": "bố|cha|ba", "Fedup": "chán ngán|chán", "Fever": "sốt",
    "Fish": "con cá|cá", "Friday": "thứ sáu", "Friend": "bạn bè|bạn", "Gift": "món quà|quà",
    "Giraffe": "hươu cao cổ", "Girl": "cô gái|bé gái", "Give": "cho|đưa", "God": "chúa|thần|thượng đế",
    "Good_Morning": "chào buổi sáng", "Good_afternoon": "chào buổi chiều", "Good_evening": "chào buổi tối",
    "Good_night": "chúc ngủ ngon", "Grandfather": "ông", "Grandmother": "bà", "Green": "màu xanh lá|xanh lá",
    "Grey": "màu xám|xám", "Ground": "mặt đất|sân", "Gun": "súng|khẩu súng", "Hat": "cái mũ|mũ|nón",
    "Hello": "xin chào|chào", "Horse": "con ngựa|ngựa", "Hospital": "bệnh viện", "Hour": "giờ|tiếng",
    "House": "ngôi nhà|nhà", "Hug": "ôm", "Husband": "chồng", "I": "tôi|mình", "India": "ấn độ",
    "Injury": "chấn thương|vết thương", "Interview": "phỏng vấn", "Job": "công việc|việc làm",
    "Jump": "nhảy", "Karnataka": "karnataka", "Key": "chìa khóa", "King": "vua|nhà vua",
    "Kitchen": "nhà bếp|bếp", "Knife": "con dao|dao", "Lamp": "đèn|cái đèn", "Laptop": "máy tính xách tay|laptop",
    "Lawyer": "luật sư", "Lemon": "quả chanh|chanh", "Letter": "lá thư|thư", "Library": "thư viện",
    "Lion": "sư tử", "Location": "vị trí|địa điểm", "Lock": "ổ khóa|khóa", "Man": "đàn ông|người đàn ông",
    "Manager": "quản lý|người quản lý", "Market": "chợ", "Marriage": "hôn nhân|đám cưới|kết hôn",
    "Maths": "toán|toán học", "Maybe": "có lẽ|có thể", "Mean": "nghĩa là|có nghĩa", "Medicine": "thuốc",
    "Minute": "phút", "Monday": "thứ hai", "Money": "tiền", "Monkey": "con khỉ|khỉ", "Month": "tháng",
    "Morning": "buổi sáng", "Mother": "mẹ|má", "Mouse": "con chuột|chuột", "Neighbour": "hàng xóm",
    "Newspaper": "báo|tờ báo", "Nice": "tốt đẹp|hay", "Night": "ban đêm|đêm", "Office": "văn phòng",
    "Onion": "củ hành|hành", "Orange": "quả cam|cam|màu cam", "Page": "trang", "Paint": "sơn|vẽ",
    "Pant": "quần", "Paper": "giấy", "Parent": "cha mẹ|bố mẹ", "Park": "công viên", "Patient": "bệnh nhân",
    "Peace": "hòa bình", "Peacock": "con công|công", "Pen": "bút mực|bút", "Pencil": "bút chì",
    "Photograph": "bức ảnh|ảnh|chụp ảnh", "Pigeon": "chim bồ câu|bồ câu", "Pink": "màu hồng|hồng",
    "Plane": "máy bay", "Player": "cầu thủ|người chơi", "Pleased": "hài lòng|vui lòng", "Pocket": "túi áo",
    "Police": "cảnh sát|công an", "Pour": "rót|đổ", "President": "tổng thống|chủ tịch", "Price": "giá|giá cả",
    "Priest": "linh mục|thầy tu", "Queen": "nữ hoàng", "Race": "cuộc đua|đua", "Radio": "đài|radio",
    "Radish": "củ cải", "Red": "màu đỏ|đỏ", "Religion": "tôn giáo", "Reporter": "phóng viên",
    "Restaurant": "nhà hàng", "Ring": "chiếc nhẫn|nhẫn", "Saturday": "thứ bảy", "School": "trường học|trường",
    "Science": "khoa học", "Screen": "màn hình", "Season": "mùa", "Second": "giây", "Secretary": "thư ký",
    "Shoes": "giày|đôi giày", "Shop": "cửa hàng|cửa hiệu", "Sign": "ký hiệu|biển báo", "Sister": "chị gái|em gái|chị em gái",
    "Skirt": "chân váy|váy", "Soap": "xà phòng", "Soldier": "người lính|lính|binh sĩ", "Son": "con trai",
    "Sparrow": "chim sẻ", "Sport": "thể thao", "Spring": "mùa xuân", "Still": "vẫn|vẫn còn",
    "Street": "đường phố|phố", "Student": "học sinh|sinh viên", "Suit": "bộ com lê|com lê|vest",
    "Summer": "mùa hè", "Sunday": "chủ nhật", "Switch": "công tắc", "T-Shirt": "áo phông|áo thun",
    "Table": "cái bàn|bàn", "Tea": "trà|chè", "Teacher": "giáo viên|thầy giáo|cô giáo", "Team": "đội|nhóm",
    "Technology": "công nghệ", "Telephone": "điện thoại", "Television": "tivi|ti vi|truyền hình",
    "Temple": "đền|chùa", "Thank_you": "cảm ơn|cám ơn", "Thursday": "thứ năm", "Tiger": "con hổ|hổ|cọp",
    "Time": "thời gian", "Today": "hôm nay", "Tomorrow": "ngày mai|mai", "Tool": "dụng cụ|công cụ",
    "Train": "tàu hỏa|tàu", "Train_Station": "ga tàu|nhà ga", "Transportation": "giao thông|phương tiện",
    "Truck": "xe tải", "Tuesday": "thứ ba", "Turtle": "con rùa|rùa", "Ugly": "xấu|xấu xí",
    "Umbrella": "cái ô|ô|dù", "Uncle": "chú|bác|cậu", "University": "đại học|trường đại học",
    "Vegetables": "rau|rau củ", "Volcano": "núi lửa", "Waiter": "bồi bàn|phục vụ", "War": "chiến tranh",
    "Wednesday": "thứ tư", "Week": "tuần", "White": "màu trắng|trắng", "Wife": "vợ", "Window": "cửa sổ",
    "Winter": "mùa đông", "Woman": "phụ nữ|người phụ nữ", "Writer": "nhà văn", "Wrong": "sai",
    "Year": "năm", "Yellow": "màu vàng|vàng", "Yesterday": "hôm qua", "alive": "còn sống|sống",
    "bad": "tệ|xấu", "big_large": "to|lớn", "cheap": "rẻ", "clean": "sạch|sạch sẽ", "cold": "lạnh",
    "cool": "mát|mát mẻ", "curved": "cong", "dead": "chết|đã chết", "deep": "sâu", "dirty": "bẩn|dơ",
    "dry": "khô", "expensive": "đắt|mắc", "famous": "nổi tiếng", "fast": "nhanh", "female": "nữ|giống cái",
    "flat": "phẳng", "good": "tốt", "happy": "vui|hạnh phúc|vui vẻ", "hard": "cứng|khó", "he": "anh ấy|ông ấy",
    "healthy": "khỏe mạnh|khỏe", "heavy": "nặng", "high": "cao", "hot": "nóng", "it": "nó",
    "light": "nhẹ", "long": "dài", "loose": "lỏng|rộng", "loud": "to tiếng|ồn ào", "low": "thấp",
    "male": "nam|giống đực", "narrow": "hẹp", "new": "mới", "old": "cũ|già", "poor": "nghèo",
    "quiet": "yên tĩnh|im lặng", "rich": "giàu", "sad": "buồn", "shallow": "nông|cạn", "she": "cô ấy|bà ấy",
    "short": "ngắn|thấp", "sick": "ốm|bệnh", "slow": "chậm", "small_little": "nhỏ|bé", "soft": "mềm",
    "strong": "mạnh|khỏe", "tall": "cao", "they": "họ|bọn họ", "thick": "dày", "thin": "mỏng|gầy",
    "tight": "chật|chặt", "train_ticket": "vé tàu", "warm": "ấm|ấm áp", "we": "chúng tôi|chúng ta",
    "weak": "yếu", "wet": "ướt", "wide": "rộng", "you": "bạn|cậu", "young": "trẻ",
}

# Extra English aliases beyond the folder name.
EN_EXTRA = {
    "Cell_phone": ["mobile", "mobile phone", "phone"], "Telephone": ["phone"], "Television": ["tv"],
    "T-Shirt": ["tshirt", "t shirt"], "Maths": ["math", "mathematics"], "Pant": ["pants", "trousers"],
    "Fedup": ["fed up"], "Alright": ["all right", "okay", "ok"], "Colour": ["color"],
    "Grey": ["gray"], "Neighbour": ["neighbor"], "Thank_you": ["thanks"], "Photograph": ["photo"],
    "Hello": ["hi"], "Plane": ["airplane", "aeroplane"], "Shoes": ["shoe"], "Vegetables": ["vegetable"],
    "Brinjal": ["eggplant", "aubergine"], "Chilli": ["chili", "chilly"], "Train_Station": ["railway station"],
    "Bicycle": ["bike", "cycle"], "Marriage": ["wedding", "married"], "Parent": ["parents"],
    "Laptop": ["notebook computer"], "I": ["me", "my"], "we": ["us", "our"], "they": ["them", "their"],
    "he": ["him", "his"], "she": ["her"], "you": ["your"], "Death": ["die", "died"], "dead": ["died"],
    "Cook": ["cooking"], "Drink": ["drinking"], "Cry": ["crying"], "Jump": ["jumping"],
    "Mother": ["mom", "mum", "mummy"], "Father": ["dad", "daddy"], "Grandfather": ["grandpa"],
    "Grandmother": ["grandma"], "Child": ["children", "kid", "kids"], "Woman": ["women"], "Man": ["men"],
    "Student": ["students"], "Friend": ["friends"], "Clothing": ["clothes"],
}

_STOP = {"a", "an", "the", "is", "am", "are", "was", "were", "be", "to", "of", "and", "in", "on", "at", "for",
         "do", "does", "did", "this", "that", "very", "so",
         "ở", "và", "là", "của", "thì", "một", "những", "các", "đang", "đã", "sẽ", "rất", "với", "có", "này", "kia", "bị", "được"}


def english_aliases(label: str) -> list[str]:
    base = label.replace("_", " ").lower()
    out = [base]
    if label in ("big_large", "small_little"):
        out = base.split()
    out += [a.lower() for a in EN_EXTRA.get(label, [])]
    return list(dict.fromkeys(out))


def display(label: str) -> dict:
    en = english_aliases(label)
    vi = VI.get(label, "").split("|") if VI.get(label) else []
    shown = " / ".join(en[:2]) if label in ("big_large", "small_little") else en[0]
    return {"label": label, "en": shown, "vi": vi[0] if vi else "", "en_aliases": en, "vi_aliases": vi}


def tokenize(text: str) -> list[str]:
    return re.findall(r"[^\W_]+(?:[-'][^\W_]+)*", text.lower())


def singular(word: str) -> list[str]:
    forms = [word]
    if word.endswith("ies") and len(word) > 4:
        forms.append(word[:-3] + "y")
    if word.endswith("es") and len(word) > 3:
        forms.append(word[:-2])
    if word.endswith("s") and len(word) > 2:
        forms.append(word[:-1])
    return forms


def is_stopword(word: str) -> bool:
    return word in _STOP
