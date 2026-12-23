import {useEffect, useState} from 'react'
import {Activity, X} from 'lucide-react'

type Checks = {postgresql:boolean; chromadb:boolean; ollama:boolean}
type Stats = {requests:number; server_errors:number; chat_busy:boolean; chat_p50_ms:number|null; chat_p95_ms:number|null}

export function ServiceStatus(){
  const [open,setOpen] = useState(false)
  const [checks,setChecks] = useState<Checks|null>()
  const [stats,setStats] = useState<Stats>()
  useEffect(()=>{
    const controller = new AbortController()
    async function refresh(){
      const signal = AbortSignal.any([controller.signal,AbortSignal.timeout(12000)])
      try {
        const response = await fetch('/ready',{signal})
        const data = await response.json()
        setChecks(data.checks ?? null)
        if(open){
          const result = await fetch('/metrics',{signal})
          setStats(result.ok?await result.json():undefined)
        }
      } catch {
        if(!controller.signal.aborted){setChecks(null);setStats(undefined)}
      }
    }
    void refresh()
    const timer = window.setInterval(refresh,open?15000:60000)
    function close(event:KeyboardEvent){if(event.key==='Escape') setOpen(false)}
    window.addEventListener('keydown',close)
    return ()=>{controller.abort();clearInterval(timer);window.removeEventListener('keydown',close)}
  },[open])
  const ready = checks && Object.values(checks).every(Boolean)
  const seconds = (ms:number|null)=>ms===null?'—':(ms/1000).toFixed(1)+' s'
  return <div className="relative ml-auto text-sm">
    <button className="flex items-center gap-2 rounded-lg p-2 hover:bg-slate-100"
      aria-expanded={open} aria-label="Service status" onClick={()=>setOpen(!open)}>
      <Activity size={18} className={ready?'text-sea':'text-amber-600'}/>
      {checks===undefined?'Checking':ready?'Online':checks?'Degraded':'Offline'}
    </button>
    {open && <section className="absolute right-0 z-20 mt-2 w-72 max-w-[88vw] rounded-xl border border-slate-200 bg-white p-5 shadow-lg">
      <div className="mb-3 flex items-center justify-between font-semibold">Service status
        <button aria-label="Close status" onClick={()=>setOpen(false)}><X size={18}/></button>
      </div>
      {checks ? Object.entries(checks).map(([key,ok])=>
        <div key={key} className="flex justify-between py-1">
          {{postgresql:'PostgreSQL',chromadb:'ChromaDB',ollama:'Ollama models'}[key]}
          <span className={ok?'text-sea':'text-amber-700'}>{ok?'Ready':'Unavailable'}</span>
        </div>) : <p>{checks===null?'Cannot reach the service.':'Checking services…'}</p>}
      {stats && <div className="mt-3 space-y-1 border-t border-slate-200 pt-3">
        <p>Chat worker · {stats.chat_busy?'Busy':'Idle'}</p>
        <p>Requests · {stats.requests}</p><p>Server errors · {stats.server_errors}</p>
        <p>Median chat time · {seconds(stats.chat_p50_ms)}</p>
        <p>95th percentile · {seconds(stats.chat_p95_ms)}</p>
        <p className="pt-2 text-xs text-slate-500">All accounts since startup. Times cover up to 500 recent successful requests.</p>
      </div>}
    </section>}
  </div>
}
