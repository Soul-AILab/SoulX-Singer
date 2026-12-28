"""Generate the comparison page using screenshots from the four native windows."""

from base64 import b64encode
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREV = ROOT / "design/previews"
NAMES = ["夜场谱架", "钴蓝调音台", "硫黄标尺", "灰绿磁带机"]
DESCRIPTIONS = [
    "左手边改歌词和半音，右侧看整句和逐音编辑，底部控制走带。",
    "参考人声与整段旋律并排，左侧随时转录或分离，宽行距便于核对歌词。",
    "左侧集中管理素材，右侧保留大卷帘，音符属性横排在下沿。",
    "左侧单独控制走带，右侧切换音频工具，中央编辑区保持固定。",
]


def generate():
    figures = []
    for letter, title, desc in zip("ABCD", NAMES, DESCRIPTIONS):
        img = b64encode((PREV / (letter + ".png")).read_bytes()).decode()
        figures.append(
            f'<article id="{letter}"><header><h2>{letter}　{title}</h2><p>{desc}</p></header><button class="screen" aria-label="放大 {title}"><img src="data:image/png;base64,{img}" alt="{title} 桌面原型"></button></article>'
        )
    html = (
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Loxi Singer Studio · UI 选型</title><style>
*{box-sizing:border-box}body{margin:0;background:#f1efe9;color:#1e2221;font:15px system-ui,sans-serif}main{max-width:1880px;margin:auto;padding:22px 3vw 40px}h1{margin:0 0 14px;font-size:24px}nav{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:22px}button{cursor:pointer;color:inherit;font:inherit}nav button,dialog button{background:white;border:1px solid #95988d;border-radius:3px;padding:7px 12px}nav button[aria-pressed=true]{background:#243a31;color:white}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:26px 18px}.single{grid-template-columns:1fr}header{margin:0 0 7px}h2{font-size:17px;margin:0 0 4px}p{margin:0;color:#535957}.screen{width:100%;display:block;padding:0;border:1px solid #80877c;background:white;cursor:zoom-in}.screen img{display:block;width:100%}dialog{border:0;padding:0;background:#171a19;max-height:98vh;max-width:98vw;overflow:auto}dialog img{display:block;max-width:none}dialog button{position:sticky;top:6px;left:6px}dialog::backdrop{background:#111b}@media(max-width:800px){.grid{grid-template-columns:1fr}}
</style><main><h1>Loxi Singer Studio · UI 选型</h1><nav aria-label="切换预览"></nav><section class="grid">"""
        + "".join(figures)
        + """</section></main><dialog><button>关闭原图</button><img alt="原始尺寸截图"></dialog><script>
const items=[...document.querySelectorAll('article')],grid=document.querySelector('.grid'),nav=document.querySelector('nav'),dialog=document.querySelector('dialog');let selected=0;
function choose(i){selected=i;[...nav.children].forEach((b,n)=>b.setAttribute('aria-pressed',i===n));items.forEach((a,n)=>a.hidden=i!==0&&i!==n+1);grid.classList.toggle('single',i!==0)}
['四套并排',...items.map(a=>a.querySelector('h2').textContent)].forEach((s,i)=>{const b=document.createElement('button');b.textContent=s;b.onclick=()=>choose(i);nav.append(b)});
items.forEach(a=>a.querySelector('button').onclick=()=>{dialog.querySelector('img').src=a.querySelector('img').src;dialog.showModal()});
dialog.querySelector('button').onclick=()=>dialog.close();document.onkeydown=e=>{if(!dialog.open&&'01234'.includes(e.key)&&e.key.length===1)choose(Number(e.key))};choose(0)
</script></html>"""
    )
    (PREV / "index.html").write_text(html, encoding="utf8")


if __name__ == "__main__":
    generate()
