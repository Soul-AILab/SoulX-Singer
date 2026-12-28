"""Rebuild the original lead sheets with the desktop Python environment."""

import json
from pathlib import Path
from studio.score import Note, Score, export_midi, segments

# title / groove / tempo / four melodic phrases (degrees, 8 = high tonic) / lyric lines
SONGS = {
    "zh": """橘子电台|轻流行|106|3565321 2356532 5686535 4323211|橘子滚过旧窗台/收音机里云散开/我把晴天调一格/让你听见花盛开
潮汐列车|民谣|88|1235532 2346654 3568765 5312321|铁轨穿过浅蓝湾/潮水追着末班船/我在车窗画座山/等它靠上你的岸
纸灯游行|圆舞曲|123|1358653 2467654 5654323 2532121|提一盏灯去赶集/月亮藏在纸缝里/走过三条青石巷/照见小时候的你
无人便利店|律动|110|3356365 2245254 6687563 5432231|冰柜亮成一片海/汽水冒出小岛来/夜班只有猫和我/分一袋糖等天白
六月的修伞铺|慢板|76|6532356 5431232 3568685 6535321|巷口挂着半场雨/银针缝好旧天气/你撑开那一朵蓝/六月就从手中起
逆风邮差|摇滚|136|1155653 2266765 5887656 5435211|背着清晨翻过桥/风把信封吹得高/收件人是昨天我/说声出发还不早
盐和星光|民谣|94|5321353 6423242 3565856 5323121|撒一把盐进汤里/海就坐在餐桌边/星光沾上白瓷碗/一口喝光这夏天
胶片花房|圆舞曲|116|3213565 4324654 6535687 8653231|底片晾在花房中/每张相片都有风/等到花苞都睁眼/黑白也能洗出红
屋顶接力|律动|118|5653323 6564434 7886565 3523211|楼顶晾衣绳微斜/一件白衫递给夜/谁把晚霞往下传/落在街角那双鞋
北窗慢雪|慢板|70|8532123 7543232 3565356 4321321|雪把北窗写成诗/笔画比呼吸还迟/我用指尖留个洞/看你回家第几时""",
    "en": """Copper Moon|民谣|96|1356532 2467543 5687653 3253211|We found a moon made of brass/Hung it up high in the glass/Now when the dark takes the street/Gold pools of light warm our feet
Blue Ink|慢板|78|6532135 5432123 3565865 4325321|Blue ink ran out of my pen/Left me a cove full of small/Ships made of words I once knew/All set their sails out for you
Kite Club|摇滚|142|3355886 2244775 5688785 6543211|Tie up the string to my bike/Ride to the top of the dike/One quick tug and off we fly/Two dots of red in the sky
Tin Roof Band|律动|112|5532635 4421524 6653876 5325311|Rain taps a tune on the tin/First comes the bass then we spin/Clap on the beat with your shoes/This is the band that we choose
Clock Shop|圆舞曲|120|3123563 4234674 5687565 4321321|Each clock is set to its own/Time in the shop made of stone/One takes a breath when we kiss/That is the one I will miss
Side Street Sun|轻流行|108|2356523 3457634 5686853 2543231|Sun slips in through a side street/Paints half a heart on each seat/Move just a bit to the right/Now they are one in the light
Low Tide Map|民谣|84|8653235 7654324 5356865 4323121|We drew a map in the sand/Marked where the wild reeds would stand/Tide took the roads out to sea/Left just your hand next to me
Night Shift|律动|126|3135653 4246764 8586765 5323121|Last train is gone for the night/We keep the shop full of light/Steam draws a face on the door/One cup for me and one more
Green Thread|圆舞曲|114|5313235 6424346 7865853 2432121|Green thread caught fast on a thorn/Trails from the coat I have worn/Trace the long line through the snow/Right to the place we should go
Slow Sparks|慢板|72|1236563 2347654 3568753 5321231|Slow sparks drift out of the grate/We stay up long past the late/Chime of the bell down the hall/No need to speak now at all""",
    "yue": """叮叮尾班車|轻流行|104|3523563 2465654 5685365 3215321|叮叮開到街尾站/你話行多兩個彎/我將車票摺成帆/等佢慢慢過對岸
街市清晨|律动|114|5536235 4425124 6658356 5321321|街市開檔天未光/阿姐揀咗兩斤糖/你話今晚煲碗湯/記住預埋我嗰份
天台吹水|民谣|92|3212356 4323465 5358653 2532321|天台張凳有啲斜/你拎兩罐凍啤嚟/傾到隔籬熄晒燈/仲有半句未講低
落雨收衫|摇滚|134|1553656 2664765 5886535 5432131|落雨收衫快啲啦/你喺窗邊笑到傻/一雙白襪飛過街/掛咗喺人哋屋企
茶餐廳的鐘|圆舞曲|117|3568532 2457643 6535658 7532321|茶餐廳個鐘慢咗/我叫多杯凍奶茶/等你兜個圈返嚟/仲有半塊多士呀
小巴過海|律动|122|3365653 2254542 6685653 5235321|小巴轉入隧道口/你喺後排揮吓手/成條路啲燈閃過/好似星星排住走
樓梯燈|慢板|74|8656532 7545323 5687535 4325321|樓梯燈又壞咗喇/你話唔使咁驚青/我數住你嘅腳步/一步一步跟返屋
榕樹頭|民谣|89|1353256 2464354 5686532 3532121|榕樹頭有張石凳/坐低抖吓食支冰/你講細個嗰啲事/笑到雀仔都想聽
海旁單車|轻流行|109|2353856 3465765 5687563 5231231|海旁踩車唔好急/等埋後面嗰陣風/佢帶住鹹鹹海味/一路跟我哋返工
窗邊紙船|圆舞曲|111|5323568 7546542 3565863 4323521|窗邊摺隻小紙船/寫低今日好掛住/你話聽朝潮水到/就會送到你嗰邊""",
}
# Each row is two bars in eighths. A zero marks a one-eighth breath.
RHYTHMS = {
    "圆舞曲": ["2112 123", "1122 213", "1212 114", "2112 213"],
    "慢板": ["3212 224", "2222 134", "1322 323", "3122 224"],
    "摇滚": ["1124 233", "2213 2140", "3113 332", "2222 215"],
    "律动": ["1322 314", "3113 233", "2132 1240", "1313 323"],
    "民谣": ["2222 134", "3122 224", "2114 3130", "2213 224"],
    "轻流行": ["2213 134", "1223 2230", "3122 314", "2114 224"],
}


def build(dest):
    dest.mkdir(parents=True, exist_ok=True)
    index = []
    for language, collection in SONGS.items():
        for number, row in enumerate(collection.splitlines(), 1):
            name, style, tempo, melody, words = row.split("|")
            meter = 3 if style == "圆舞曲" else 4
            slug = f"{language}-{number:02}"
            score = Score(name, int(tempo), meter, language=language)
            abc = [
                f"X:{len(index) + 1}",
                f"T:{name}",
                f"M:{meter}/4",
                "L:1/8",
                f"Q:1/4={tempo}",
                "K:C",
            ]
            tick = 0
            for i, (degrees, lyric) in enumerate(
                zip(melody.split(), words.split("/"), strict=True)
            ):
                tokens = lyric.split() if language == "en" else list(lyric)
                assert len(tokens) == len(degrees) == 7, (name, lyric)
                j = 0
                bars = []
                for rhythm in RHYTHMS[style][(number + i) % 4].split():
                    symbols = []
                    for digit in rhythm:
                        length = int(digit or 1) or 1
                        if digit == "0":
                            symbols.append("z")
                        else:
                            degree = int(degrees[j]) - 1
                            pitch = [60, 62, 64, 65, 67, 69, 71, 72][degree]
                            score.notes.append(
                                Note(tick, length * 240, pitch, tokens[j])
                            )
                            symbols.append(
                                "CDEFGABc"[degree] + (digit if length > 1 else "")
                            )
                            j += 1
                        tick += length * 240
                    assert tick % (meter * 480) == 0
                    bars.append(" ".join(symbols))
                abc.extend(
                    [
                        " | ".join(bars) + (" |]" if i == 3 else " |"),
                        "w: " + " ".join(tokens),
                    ]
                )
            score.tail_ticks = tick - score.notes[-1].end
            segments(score)
            export_midi(score, dest / (slug + ".mid"))
            (dest / (slug + ".abc")).write_text("\n".join(abc) + "\n", encoding="utf8")
            index.append(
                dict(
                    id=slug,
                    title=name,
                    style=style,
                    bpm=int(tempo),
                    language=language,
                    lyrics=words.split("/"),
                )
            )
    (dest / "catalog.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    build(Path(__file__).resolve().parents[1] / "engine/examples/midi")
