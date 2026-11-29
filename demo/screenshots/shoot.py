# Usage: python shoot.py http://127.0.0.1:8000/ <output-dir>   (needs playwright + chromium)
import sys, asyncio
from playwright.async_api import async_playwright
BASE=sys.argv[1]; OUT=sys.argv[2]
async def main():
  async with async_playwright() as p:
    b=await p.chromium.launch()
    for name,vp,mobile in [("phone",{"width":390,"height":844},True),("desktop",{"width":1440,"height":900},False)]:
      ctx=await b.new_context(viewport=vp,device_scale_factor=2 if mobile else 1,is_mobile=mobile,has_touch=mobile)
      pg=await ctx.new_page()
      await pg.goto(BASE,wait_until="networkidle")
      await pg.wait_for_selector(".sug")
      await pg.screenshot(path=f"{OUT}/{name}-1-welcome.png")
      sw=await pg.evaluate("[document.documentElement.scrollWidth, innerWidth]")
      await pg.click(".sug >> nth=2")
      await pg.wait_for_selector(".work-head.done",timeout=30000)
      await pg.wait_for_timeout(800)
      await pg.screenshot(path=f"{OUT}/{name}-2-reply.png")
      await pg.click(".work-head.done"); await pg.wait_for_timeout(400)
      await pg.click(".chip.subagent >> nth=0 >> button"); await pg.wait_for_timeout(500)
      await pg.evaluate("document.querySelector('.chip.subagent').scrollIntoView({block:'start'})"); await pg.wait_for_timeout(300)
      await pg.screenshot(path=f"{OUT}/{name}-3-steps-open.png")
      await pg.fill("#input","tell me a joke"); await pg.click("#send")
      await pg.wait_for_selector(".reply.fallback",timeout=20000); await pg.wait_for_timeout(500)
      await pg.screenshot(path=f"{OUT}/{name}-4-fallback.png")
      await pg.fill("#input","how much is workers ai?"); await pg.keyboard.press("Enter") if not mobile else await pg.click("#send")
      await pg.wait_for_function("document.querySelectorAll('.work-head.done').length>=2",timeout=30000)
      sw2=await pg.evaluate("[document.documentElement.scrollWidth, innerWidth]")
      small=await pg.evaluate("""[...document.querySelectorAll('button,a.icon-btn')].filter(e=>e.offsetParent).map(e=>{const r=e.getBoundingClientRect();return [e.className||e.tagName, Math.round(r.width), Math.round(r.height)]}).filter(x=>x[2]<44 || x[1]<44)""")
      if mobile:
        await pg.click("#input"); await pg.set_viewport_size({"width":390,"height":480}); await pg.wait_for_timeout(500)
        await pg.screenshot(path=f"{OUT}/{name}-5-keyboard-open.png")
        kb=await pg.evaluate("[document.querySelector('.composer').getBoundingClientRect().bottom, innerHeight]")
        print("composer bottom vs viewport with keyboard", kb)
      print(name,"scrollWidth/innerWidth",sw,sw2,"small targets",small[:8])
      await ctx.close()
    await b.close()
asyncio.run(main())
