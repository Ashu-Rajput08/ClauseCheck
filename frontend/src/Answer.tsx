import {useState} from 'react'
import {Check, ChevronDown, Copy, FileText, ThumbsDown, ThumbsUp} from 'lucide-react'

export type Result = {
  answer: string
  decision: string
  citations: {policy_id:string; clause:string; page:number; text:string}[]
}

export function Answer({result}: {result:Result}) {
  const [notice,setNotice] = useState('')
  const [vote,setVote] = useState('')
  async function copy() {
    try {
      await navigator.clipboard.writeText(result.answer)
      setNotice('Copied')
    } catch {
      setNotice('Select the text to copy it manually.')
    }
    setTimeout(()=>setNotice(''),2500)
  }
  return <div className="flex gap-3 sm:gap-4">
    <span className="grid size-8 shrink-0 place-items-center rounded-full bg-sea text-white"><Check size={20} strokeWidth={3}/></span>
    <div className="min-w-0 flex-1 pt-1">
      {result.decision !== 'ANSWER' && <p className="mb-2 text-sm font-semibold text-sea capitalize">{result.decision.toLowerCase().replaceAll('_',' ')}</p>}
      <p className="whitespace-pre-wrap leading-7">{result.answer}</p>
      {result.citations.map((source,i)=>
        <details key={i} className="group mt-4 rounded-xl border border-slate-200 bg-slate-50/70">
          <summary className="flex items-center gap-2.5 p-3 text-sm font-medium hover:text-sea">
            <FileText size={20} className="text-red-600"/>
            <span className="flex-1">Employee Policy Manual · § {source.clause} · Page {source.page}</span>
            <ChevronDown size={17} className="group-open:rotate-180"/>
          </summary>
          <p className="border-t border-slate-200 p-4 text-sm leading-6 whitespace-pre-wrap">{source.policy_id} · {source.text}</p>
        </details>)}
      <div className="mt-3 flex flex-wrap items-center gap-1 text-sm text-slate-500">
        <button aria-label="Copy answer" onClick={copy} className="rounded p-2 hover:bg-slate-100"><Copy size={17}/></button>
        <span className="mx-1 h-4 border-l border-slate-200"/>
        {['Helpful','Unhelpful'].map(label=>
          <button key={label} aria-pressed={vote===label} aria-label={label}
            onClick={()=>setVote(vote===label?'':label)}
            className="rounded p-2 hover:bg-slate-100 aria-pressed:bg-teal-50 aria-pressed:text-sea">
            {label==='Helpful'?<ThumbsUp size={17}/>:<ThumbsDown size={17}/>}
          </button>)}
        <span role="status">{notice || (vote && vote+' · this tab only')}</span>
      </div>
    </div>
  </div>
}
