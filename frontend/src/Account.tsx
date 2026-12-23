import {useEffect, useState, type ReactNode} from 'react'
import {Check, LockKeyhole} from 'lucide-react'

type Session = {username:string; logout:()=>void}

export function Account({children}:{children:(session:Session)=>ReactNode}){
  const [username,setUsername] = useState('')
  const [signup,setSignup] = useState(false)
  const [pending,setPending] = useState(true)
  const [error,setError] = useState('')
  const legacy = ['localhost','127.0.0.1'].includes(location.hostname) && localStorage.getItem('clausecheck.key')

  useEffect(()=>{
    async function refresh(){
      try {
        const res = await fetch('/auth/me',{cache:'no-store'})
        if(res.status===401) setUsername('')
        else if(res.ok) setUsername((await res.json()).username)
        else throw new Error()
      } catch {setUsername('');setError('Unable to check your session. Please sign in again.')}
      finally {setPending(false)}
    }
    function changed(e:StorageEvent){
      if(e.key==='clausecheck.changed') location.reload()
    }
    void refresh()
    window.addEventListener('storage',changed)
    window.addEventListener('focus',refresh)
    const timer = window.setInterval(refresh,60000)
    return ()=>{
      window.removeEventListener('storage',changed)
      window.removeEventListener('focus',refresh)
      window.clearInterval(timer)
    }
  },[])

  async function submit(form?:FormData){
    setPending(true)
    setError('')
    const operation = !form?'logout':signup?'register':'login'
    const importing = form?.has('import') && signup
    try {
      const response = await fetch('/auth/'+operation,{
        method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify(form?{
          username:form.get('username'), password:form.get('password'),
          legacy_key:importing?legacy:undefined
        }:{})
      })
      if(!response.ok){
        const detail = (await response.json()).detail
        setError(typeof detail==='string'?detail:'Please try again.')
        return
      }
      if(importing) localStorage.removeItem('clausecheck.key')
      localStorage.setItem('clausecheck.changed',crypto.randomUUID())
      if(!form) sessionStorage.removeItem('clausecheck.active')
      location.reload()
    } catch {setError('Could not reach the server. Please try again.')}
    finally {setPending(false)}
  }
  if(username) return <>
    {error && <div role="alert" className="fixed top-2 right-2 z-50 bg-white p-3 text-red-700">{error}</div>}
    {children({username,logout:()=>void submit()})}
  </>
  return <main className="grid min-h-dvh place-items-center bg-[#0c1e33] px-5 py-10">
    <section className="w-full max-w-[420px]">
      <div className="mb-7 flex items-center justify-center gap-3 text-2xl font-bold tracking-tight text-white">
        <Check className="size-9 rounded-lg bg-[#7deade] p-1 text-ink" strokeWidth={3.4}/>ClauseCheck
      </div>
      <form className="space-y-5 rounded-2xl bg-white p-6 shadow-xl sm:p-9"
        onSubmit={e=>{e.preventDefault();void submit(new FormData(e.currentTarget))}}>
        <div><h1 className="text-2xl font-semibold tracking-tight">{signup?'Create your account':'Sign in'}</h1>
          <p className="mt-2 text-sm text-slate-600">{signup?'Save policy conversations to your own account.':'Continue to your policy assistant and saved chats.'}</p></div>
        <label className="block text-sm font-medium">Username
          <input name="username" required autoComplete="username" autoCapitalize="none" minLength={3} maxLength={32}
            pattern="[a-zA-Z0-9_.\-]{3,32}" title="3–32 letters, digits, dots, underscores or hyphens"
            className="mt-2 w-full rounded-lg border border-slate-300 p-3 text-base"/>
        </label>
        <label className="block text-sm font-medium">Password
          <input name="password" type="password" autoComplete={signup?'new-password':'current-password'}
            required minLength={12} maxLength={128} className="mt-2 w-full rounded-lg border border-slate-300 p-3 text-base"/>
          {signup && <span className="mt-2 block text-xs font-normal text-slate-600">Use 12–128 characters.</span>}
        </label>
        {signup && legacy && <label className="flex items-start gap-2 text-sm"><input type="checkbox" name="import" className="mt-1 accent-sea"/>Import previous chats from this browser. Select only if they are yours.</label>}
        {error && <p role="alert" className="text-sm text-red-700">{error}</p>}
        <button disabled={pending} className="flex w-full items-center justify-center gap-2 rounded-lg bg-sea py-3 font-semibold text-white disabled:opacity-60"><LockKeyhole size={17}/>{signup?'Create account':'Sign in'}</button>
        <button type="button" onClick={()=>{setSignup(!signup);setError('')}} disabled={pending}
          className="w-full text-sm font-semibold text-sea hover:underline">{signup?'Already registered? Sign in':'Create an account'}</button>
      </form>
    </section>
  </main>
}
