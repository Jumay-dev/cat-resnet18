import { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import './style.css'

const files = import.meta.glob<string>([
  '../../data/{train,val,test}/{my_cat,other_cats}/*.{jpg,JPG,jpeg,JPEG,png,PNG}',
  '../../data/identity_pilot/test/known/{0185,0190}/*.{jpg,JPG,jpeg,JPEG,png,PNG}'
], {
  eager: true, query: '?url', import: 'default'
})
const photos = Object.entries(files).map(([path, url]) => ({
  url,
  key: path.slice('../../data/'.length),
  id: path.split('/').pop()!.split('.')[0],
  split: path.split('/').at(-3)!,
  target: path.includes('/my_cat/')
})).sort((a, b) => a.id.localeCompare(b.id))
const reference = photos.find(photo => photo.id === '0454_195') ?? photos.find(photo => photo.target && photo.split === 'val')
type Photo = { url: string; id: string; key: string; file?: File }
const first = photos.find(photo => photo.id.startsWith('0315_')) ?? photos[0]

const enrolled = [
  { id: '0190', url: new URL('../../data/identity_pilot/enroll/known/0190/0190_000.JPG', import.meta.url).href },
  { id: '0185', url: new URL('../../data/identity_pilot/enroll/known/0185/0185_009.JPG', import.meta.url).href },
  { id: '0454', url: new URL('../../data/train/my_cat/0454_087.jpg', import.meta.url).href },
]

function Experiment({ identity = false }: { identity?: boolean }) {
  const [selected, select] = useState<Photo>(first)
  const [status, setStatus] = useState<'Ready' | 'Checking…' | 'Yes' | 'No' | 'Check failed' | 'Preparing…' | 'Preparation failed'>('Ready')
  const [match, setMatch] = useState<{ label: string; nearest?: string; similarity: number; threshold: number } | null>(null)
  const [search, setSearch] = useState('')
  const [mapModel, setMapModel] = useState('frozen')
  const [enrolledOnly, setEnrolledOnly] = useState(false)
  const gallery = useRef<HTMLDialogElement>(null)
  const [uploads, setUploads] = useState<Photo[]>([])
  const [draft, setDraft] = useState(selected)
  const [error, setError] = useState('')
  const prepared = useRef<Blob | null>(null)
  const urls = useRef(new Set<string>())
  const filtered = [...uploads, ...photos].filter(photo =>
    photo.id.toLowerCase().includes(search.trim().toLowerCase()) &&
    (!enrolledOnly || enrolled.some(cat => photo.id.startsWith(cat.id + '_')))
  )
  useEffect(() => {
    const active = urls.current
    return () => { for (const url of active) URL.revokeObjectURL(url) }
  }, [])
  useEffect(() => {
    const dialog = gallery.current
    if (!dialog) return
    const observer = new IntersectionObserver(entries => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue
        const image = entry.target as HTMLImageElement
        image.src = image.dataset.src!
        observer.unobserve(image)
      }
    }, { root: dialog })
    // Keep loaded tiles mounted so reopening the dialog reuses their images.
    dialog.querySelectorAll('img[data-src]:not([src])').forEach(image => observer.observe(image))
    return () => observer.disconnect()
  }, [uploads, search, enrolledOnly])

  const busy = status === 'Preparing…' || status === 'Checking…'

  function addFile(file?: File) {
    if (!file) return
    if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type) || file.size > 10 * 1024 * 1024) {
      setError('Choose a JPEG, PNG, or WebP up to 10 MB.')
      return
    }
    const url = URL.createObjectURL(file)
    urls.current.add(url)
    const photo = { id: file.name, key: url, url, file }
    setSearch('')
    setEnrolledOnly(false)
    setUploads(items => [photo, ...items])
    setDraft(photo)
    setError('')
    gallery.current?.scrollTo(0, 0)
  }

  async function confirm() {
    gallery.current?.close()
    setMatch(null)
    select(draft)
    prepared.current = null
    if (!draft.file) { setStatus('Ready'); return }
    setStatus('Preparing…')
    try {
      const response = await fetch('/api/prepare', { method: 'POST', body: draft.file })
      if (!response.ok) throw new Error()
      prepared.current = await response.blob()
      setStatus('Ready')
    } catch {
      setStatus('Preparation failed')
    }
  }

  async function check() {
    setMatch(null)
    setStatus('Checking…')
    try {
      const response = await fetch('/api/check', { method: 'POST', body: selected.file ? prepared.current : selected.key })
      if (!response.ok) throw new Error('Prediction failed')
      const { label, embedding } = await response.json()
      if (label !== 'my_cat' && label !== 'other_cats') throw new Error('Unknown prediction')
      setMatch(embedding ?? null)
      setStatus(label === 'my_cat' ? 'Yes' : 'No')
    } catch {
      setStatus('Check failed')
    }
  }

  return <section className="experiment" aria-label={identity ? 'Cat identification' : 'Binary classifier'}>
      <div className="model-label">ResNet-18 <span> / </span> {identity ? 'Cat identification' : 'Binary classifier'}</div>
      {identity ? <h2 className="experiment-title">Which <i>cat?</i></h2> : <h1>Same <i>cat?</i></h1>}
      <p className="intro">{identity ? 'Choose a photo to look for a match among the enrolled cats.' : 'Choose a photo to check whether it shows the reference cat.'}</p>
      {reference && selected ? <>
        <div className="pair">
          <figure>
            <figcaption>Selected photo <small>{selected.id}</small></figcaption>
            <button className="frame selectable" disabled={busy} aria-label="Choose a cat photo" aria-haspopup="dialog" onClick={() => { setDraft(selected); setError(''); setSearch(''); setEnrolledOnly(false); gallery.current?.showModal() }}>
              <img src={selected.url} alt={'Selected cat, photo ' + selected.id}/>
              {status === 'Preparing…' && <span className="preparing"><span className="spinner"/>Preparing photo…</span>}
              <span className="change" hidden={status === 'Preparing…'}><span aria-hidden="true">⊞</span> Change photo</span>
            </button>
          </figure>
          <span className="is" aria-hidden="true">{identity ? '→' : 'is'}</span>
          {identity ? <div className="enrolled-group">
            <span className="group-title">Enrolled cats</span>
            <div className="enrolled-photos">{enrolled.map(cat =>
              <figure key={cat.id}><img src={cat.url} alt={'Enrollment photo of cat ' + cat.id}/><figcaption>{cat.id}</figcaption></figure>
            )}</div>
          </div> : <figure>
            <figcaption>Reference cat <small>{reference.id}</small></figcaption>
            <div className="frame"><img src={reference.url} alt={'Reference cat, photo ' + reference.id}/></div>
          </figure>}
        </div>
        <section className="controls" aria-label="Comparison">
          <button className="check" disabled={busy || (Boolean(selected.file) && !prepared.current)} onClick={check}>Check</button>
          <div className="result"><span className="micro">{identity ? 'Cat identity' : 'Reference match'}</span>
            <strong role="status">{identity && (status === 'Yes' || status === 'No')
              ? (match ? (match.label === 'unknown' ? 'Unknown' : 'Cat ' + match.label) : 'Unavailable') : status}</strong>
            {identity && match && <small>{match.label === 'unknown' && match.nearest ? 'Closest cat ' + match.nearest + ' · ' : ''}Cosine {match.similarity.toFixed(3)} · cutoff {match.threshold.toFixed(3)}</small>}
          </div>
        </section>
        {status === 'Preparation failed' && <p className="note">Choose a JPEG, PNG, or WebP up to 10 MB and 24 megapixels, then select it again.</p>}
        {identity && <details className="embedding-map"><summary>Explore the pilot embedding map</summary>
          <label className="map-model">Map encoder <select value={mapModel} onChange={e => setMapModel(e.target.value)}>
            <option value="frozen">Frozen ResNet-18 · baseline</option>
            <option value="triplet">Triplet ResNet-18 · experiment</option>
          </select></label>
          <img src={mapModel === 'triplet' ? new URL('./triplet-map.png', import.meta.url).href : new URL('./embedding-map.png', import.meta.url).href}
            alt={`UMAP of the pilot photos using the ${mapModel} encoder, colored by cat identity.`}/>
          <p>Both maps show the same photos. Each encoder has its own UMAP coordinates. Live photo checks use the separately calibrated B triplet encoder.</p>
        </details>}
        <dialog ref={gallery} aria-label="Choose a photo" onClick={e => { if (e.target === gallery.current) gallery.current.close() }}>
          <div className="dialog-inner">
            <div className="dialog-heading"><div><h2>Choose a photo</h2><small>{filtered.length} photos</small></div>
              <button className="close" aria-label="Close gallery" onClick={() => gallery.current?.close()}>×</button>
            </div>
            <label className="upload" onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); addFile(e.dataTransfer.files[0]) }}>
              Upload a photo <small>JPEG, PNG or WebP · Up to 10 MB and 24 MP</small>
              <input type="file" accept="image/jpeg,image/png,image/webp" onChange={e => { addFile(e.target.files?.[0]); e.target.value = '' }}/>
            </label>
            <div className="gallery-filters">
              <input type="search" aria-label="Search photos" placeholder="Search by cat ID or filename" value={search} onChange={e => setSearch(e.target.value)}/>
              <label><input type="checkbox" checked={enrolledOnly} onChange={e => setEnrolledOnly(e.target.checked)}/> Enrolled cats only</label>
            </div>
            {filtered.length === 0 && <p className="note">No photos match your search.</p>}
            {error && <p role="alert">{error}</p>}
            <div className="grid">{filtered.map(photo =>
              <button key={photo.url} aria-label={'Select photo ' + photo.id} aria-pressed={draft.url === photo.url}
                onClick={() => setDraft(photo)}>
                <img data-src={photo.url} decoding="async" alt=""/><small>{photo.id}</small>
              </button>)}</div>
            <footer><button className="check" disabled={!filtered.some(photo => photo.key === draft?.key)} onClick={confirm}>Select</button></footer>
          </div>
        </dialog>
      </> : <p>Add cat photos to the dataset to start comparing.</p>}
  </section>
}

function App() {
  return <>
    <header>
      <a className="brand" href="https://jumaydevs.uz"><img src="/jumay-devs.webp" alt=""/><span>Jumay<b>Devs</b></span></a>
      <span className="product">Cat Index</span>
    </header>
    <main><Experiment/><Experiment identity/></main>
  </>
}

createRoot(document.getElementById('root')!).render(<App/>)
