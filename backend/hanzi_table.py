"""普通话 (zh-cmn) 音译用字表：pinyin 音节 → 汉字。

选字原则（参考新华社外国人名译名用字习惯）：
- 读音唯一或常用读音明确，避免多音字
- 笔画简单、常见，避免不雅字
- 这张表同时充当"合法普通话音节"表：不在表里的拼音组合不会被选中
- 去掉了 dei（"得"）：大家会把它念成 de，Stapleton 曾被转写成"斯得帕尔坦"
"""

HANZI = {
    "a": "阿", "ai": "艾", "an": "安", "ang": "昂", "ao": "奥",
    "ba": "巴", "bai": "拜", "ban": "班", "bang": "邦", "bao": "保", "bei": "贝", "ben": "本", "beng": "崩",
    "bi": "比", "bian": "边", "biao": "标", "bie": "别", "bin": "宾", "bing": "冰", "bo": "博", "bu": "布",
    "ca": "擦", "cai": "采", "can": "灿", "cang": "仓", "cao": "曹", "ce": "策", "cen": "岑", "ci": "次",
    "cong": "聪", "cou": "凑", "cu": "粗", "cuan": "窜", "cui": "崔", "cun": "村", "cuo": "措",
    "cha": "查", "chai": "柴", "chan": "产", "chang": "昌", "chao": "超", "che": "车", "chen": "晨",
    "cheng": "城", "chi": "吃", "chong": "冲", "chou": "抽", "chu": "楚", "chuan": "川", "chui": "吹",
    "chun": "春", "chuo": "戳",
    "da": "达", "dai": "代", "dan": "丹", "dang": "当", "dao": "道", "de": "德", "deng": "登",
    "di": "迪", "dian": "典", "diao": "刁", "die": "迭", "ding": "丁", "diu": "丢", "dong": "东", "dou": "斗",
    "du": "杜", "duan": "段", "dui": "对", "dun": "顿", "duo": "多",
    "e": "厄", "ei": "诶", "en": "恩", "eng": "鞥", "er": "尔",
    "fa": "法", "fan": "凡", "fang": "方", "fei": "菲", "fen": "芬", "feng": "丰", "fo": "佛", "fou": "否",
    "fu": "夫",
    "ga": "嘎", "gai": "盖", "gan": "甘", "gang": "冈", "gao": "高", "ge": "格", "gei": "给", "gen": "根",
    "geng": "庚", "gong": "贡", "gou": "沟", "gu": "古", "gua": "瓜", "guai": "怪", "guan": "关",
    "guang": "光", "gui": "贵", "gun": "滚", "guo": "果",
    "ha": "哈", "hai": "海", "han": "汉", "hang": "杭", "hao": "豪", "he": "赫", "hei": "黑", "hen": "痕",
    "heng": "亨", "hong": "洪", "hou": "侯", "hu": "胡", "hua": "华", "huai": "怀", "huan": "欢",
    "huang": "黄", "hui": "惠", "hun": "浑", "huo": "霍",
    "ji": "吉", "jia": "加", "jian": "坚", "jiang": "江", "jiao": "娇", "jie": "杰", "jin": "金", "jing": "京",
    "jiong": "炯", "jiu": "久", "ju": "居", "juan": "娟", "jue": "绝", "jun": "君",
    "ka": "卡", "kai": "凯", "kan": "坎", "kang": "康", "kao": "考", "ke": "克", "ken": "肯", "keng": "坑",
    "kong": "孔", "kou": "寇", "ku": "库", "kua": "夸", "kuai": "快", "kuan": "宽", "kuang": "匡",
    "kui": "奎", "kun": "昆", "kuo": "阔",
    "la": "拉", "lai": "莱", "lan": "兰", "lang": "朗", "lao": "劳", "le": "勒", "lei": "雷", "leng": "棱",
    "li": "里", "lia": "俩", "lian": "连", "liang": "良", "liao": "辽", "lie": "列", "lin": "林", "ling": "灵",
    "liu": "刘", "long": "隆", "lou": "楼", "lu": "卢", "luan": "栾", "lun": "伦", "luo": "洛", "lv": "吕",
    "ma": "马", "mai": "迈", "man": "曼", "mang": "芒", "mao": "毛", "mei": "梅", "men": "门", "meng": "蒙",
    "mi": "米", "mian": "棉", "miao": "妙", "mie": "灭", "min": "敏", "ming": "明", "miu": "缪", "mo": "莫",
    "mou": "牟", "mu": "穆",
    "na": "娜", "nai": "奈", "nan": "南", "nang": "囊", "nao": "瑙", "ne": "讷", "nei": "内", "nen": "嫩",
    "neng": "能", "ni": "尼", "nian": "年", "niang": "娘", "niao": "鸟", "nie": "涅", "nin": "您",
    "ning": "宁", "niu": "纽", "nong": "农", "nou": "耨", "nu": "努", "nuan": "暖", "nuo": "诺", "nv": "女",
    "o": "哦", "ou": "欧",
    "pa": "帕", "pai": "派", "pan": "潘", "pang": "庞", "pao": "泡", "pei": "佩", "pen": "喷", "peng": "彭",
    "pi": "皮", "pian": "片", "piao": "漂", "pie": "撇", "pin": "品", "ping": "平", "po": "坡", "pou": "剖",
    "pu": "普",
    "qi": "奇", "qia": "恰", "qian": "千", "qiang": "强", "qiao": "乔", "qie": "切", "qin": "秦", "qing": "青",
    "qiong": "琼", "qiu": "秋", "qu": "区", "quan": "全", "que": "却", "qun": "群",
    "ran": "然", "rang": "让", "rao": "饶", "re": "热", "ren": "仁", "reng": "仍", "ri": "日", "rong": "荣",
    "rou": "柔", "ru": "如", "ruan": "阮", "rui": "瑞", "run": "润", "ruo": "若",
    "sa": "萨", "sai": "赛", "san": "三", "sang": "桑", "sao": "骚", "se": "瑟", "sen": "森", "seng": "僧",
    "si": "斯", "song": "松", "sou": "搜", "su": "苏", "suan": "酸", "sui": "随", "sun": "孙", "suo": "索",
    "sha": "沙", "shai": "晒", "shan": "山", "shang": "尚", "shao": "绍", "she": "舍", "shei": "谁",
    "shen": "申", "sheng": "生", "shi": "施", "shou": "寿", "shu": "舒", "shua": "刷", "shuai": "帅",
    "shuan": "拴", "shuang": "双", "shui": "水", "shun": "顺", "shuo": "硕",
    "ta": "塔", "tai": "泰", "tan": "坦", "tang": "唐", "tao": "陶", "te": "特", "teng": "腾", "ti": "提",
    "tian": "田", "tiao": "条", "tie": "铁", "ting": "廷", "tong": "通", "tou": "头", "tu": "图",
    "tuan": "团", "tui": "推", "tun": "吞", "tuo": "托",
    "wa": "瓦", "wai": "外", "wan": "万", "wang": "王", "wei": "威", "wen": "文", "weng": "翁", "wo": "沃",
    "wu": "乌",
    "xi": "西", "xia": "夏", "xian": "先", "xiang": "香", "xiao": "肖", "xie": "谢", "xin": "辛", "xing": "星",
    "xiong": "雄", "xiu": "修", "xu": "徐", "xuan": "宣", "xue": "雪", "xun": "逊",
    "ya": "亚", "yan": "延", "yang": "扬", "yao": "尧", "ye": "耶", "yi": "伊", "yin": "因", "ying": "英",
    "yong": "永", "you": "优", "yu": "宇", "yuan": "元", "yue": "越", "yun": "云",
    "za": "扎", "zai": "再", "zan": "赞", "zang": "藏", "zao": "早", "ze": "泽", "zei": "贼", "zen": "怎",
    "zeng": "曾", "zi": "兹", "zong": "宗", "zou": "邹", "zu": "祖", "zuan": "钻", "zui": "最", "zun": "尊",
    "zuo": "佐",
    "zha": "扎", "zhai": "宅", "zhan": "詹", "zhang": "张", "zhao": "赵", "zhe": "哲", "zhen": "珍",
    "zheng": "正", "zhi": "芝", "zhong": "中", "zhou": "周", "zhu": "朱", "zhua": "抓", "zhuan": "专",
    "zhuang": "庄", "zhui": "追", "zhun": "准", "zhuo": "卓",
}


def hanzi(pinyin: str) -> str:
    return HANZI.get(pinyin, pinyin)
