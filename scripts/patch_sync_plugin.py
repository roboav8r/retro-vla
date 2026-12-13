"""Connect fo-video-sensor-data-sync to the video player in FiftyOne 1.22.

Its panels wait for frame numbers on a timeline that the episode view no longer creates, so
they never move. This makes them follow, and seek, the player object itself. It edits the
downloaded copy in ``plugins/``; ``make plugins`` runs it.
"""

from __future__ import annotations

import sys
from pathlib import Path

START = "function Q0(){const{getName:e}=A1.useDefaultTimelineNameImperative()"
END = "return{currentFrame:t,seekFrame:C}}"
PATCHED = """function Q0(){
const L=window.recoil.useRecoilValue(window.__fos__.modalLooker);
const[f,s]=Fe.useState(null);
Fe.useEffect(()=>{
if(!L||!L.subscribeToState){s(null);return}
const u=()=>s(L.frameNumber??null);u();
return L.subscribeToState("frameNumber",u)
},[L]);
const C=Fe.useCallback(n=>{L&&L.seekToFrame&&L.seekToFrame(Math.max(n,1))},[L]);
return{currentFrame:f,seekFrame:C}}"""


def main() -> None:
    path = Path(sys.argv[1])
    code = path.read_text()
    if PATCHED in code:
        return
    if code.count(START) != 1 or code.count(END) != 1:
        sys.exit(f"error: {path} is not the version this patch was written for")
    start, end = code.index(START), code.index(END) + len(END)
    path.write_text(code[:start] + PATCHED + code[end:])


if __name__ == "__main__":
    main()
