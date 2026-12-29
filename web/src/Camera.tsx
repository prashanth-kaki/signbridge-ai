import { useEffect, useRef, useState } from 'react';
import {
  Camera as Lens,
  VideoOff,
  Undo2,
  Trash2,
  Hand,
  Check,
  ScanLine,
  ShieldCheck,
  Square,
  RotateCcw,
} from 'lucide-react';
import type { HolisticLandmarker } from '@mediapipe/tasks-vision';
import { api, Failure, errorKey, type Prediction } from './api';
import { Segment, normalize } from './landmarks';
import { Motion } from './motion';
import type { Text, Message } from './strings';

type Phase = 'off' | 'loading' | 'ready' | 'live' | 'busy' | 'review' | 'armed';
type Props = { t: Text; report: (e: Message) => void };
export function Camera({ t, report }: Props) {
  const video = useRef<HTMLVideoElement>(null);
  const resources = useRef<{
    model?: HolisticLandmarker;
    stream?: MediaStream;
    animation?: number;
    abort?: AbortController;
  }>({});
  const segment = useRef<Segment | null>(null);
  const motion = useRef<Motion | null>(null);
  const [phase, setPhase] = useState<Phase>('off');
  const [agree, setAgree] = useState(false);
  const [visible, setVisible] = useState(false);
  const [count, setCount] = useState(0);
  const [prediction, setPrediction] = useState<Prediction>();
  const [words, setWords] = useState<string[]>([]);
  const [selected, setSelected] = useState<number>();
  const running = phase !== 'off' && phase !== 'loading';
  const firstChoice = useRef<HTMLButtonElement>(null);
  const captureButton = useRef<HTMLButtonElement>(null);
  function release() {
    const previous = resources.current;
    resources.current = {};
    previous.abort?.abort();
    if (previous.animation !== undefined)
      cancelAnimationFrame(previous.animation);
    previous.stream?.getTracks().forEach((track) => track.stop());
    previous.model?.close();
    if (video.current) video.current.srcObject = null;
    segment.current = null;
    motion.current = null;
  }
  function stop() {
    release();
    setAgree(false);
    setPhase('off');
    setVisible(false);
    setPrediction(undefined);
    setSelected(undefined);
    void api('consent', 'POST', { type: 'camera', granted: false }).catch((e) =>
      report(errorKey(e)),
    );
  }
  useEffect(() => {
    function hide() {
      if (document.hidden && resources.current.abort) stop();
    }
    document.addEventListener('visibilitychange', hide);
    window.addEventListener('pagehide', release);
    return () => {
      document.removeEventListener('visibilitychange', hide);
      window.removeEventListener('pagehide', release);
      release();
    };
  }, []);
  useEffect(() => {
    if (phase === 'review') firstChoice.current?.focus();
  }, [phase]);

  async function finish() {
    motion.current = null;
    const frames = segment.current?.finish();
    segment.current = null;
    if (!frames) {
      setPhase('ready');
      report('invalid');
      return;
    }
    setPhase('busy');
    const current = resources.current;
    try {
      const response = await api<Prediction>(
        'predict',
        'POST',
        { vocab_version: 'v1', frames },
        AbortSignal.any([current.abort!.signal, AbortSignal.timeout(12000)]),
      );
      if (resources.current !== current) return;
      setPrediction(response);
      if (response.is_confident) {
        setWords((list) => [...list, response.top_k[0].label]);
        setSelected(0);
      }
      setPhase('review');
    } catch (e) {
      if (resources.current === current) {
        report(errorKey(e));
        setPhase('ready');
      }
    }
  }

  async function start() {
    setPhase('loading');
    const current = resources.current;
    current.abort = new AbortController();
    const cancelled = () => resources.current !== current;
    try {
      await api('consent', 'POST', { type: 'camera', granted: true });
      if (cancelled()) return;
      const stream = await navigator.mediaDevices
        ?.getUserMedia({
          audio: false,
          video: {
            facingMode: 'user',
            width: { ideal: 640 },
            height: { ideal: 480 },
          },
        })
        .catch(() => undefined);
      if (!stream) throw new Failure('denied');
      if (cancelled()) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      current.stream = stream;
      stream.getVideoTracks()[0].onended = () => {
        if (!cancelled()) stop();
      };
      const el = video.current!;
      el.srcObject = stream;
      await el.play();
      if (cancelled()) return;
      const { FilesetResolver, HolisticLandmarker } = await import(
        '@mediapipe/tasks-vision'
      );
      const vision = await FilesetResolver.forVisionTasks('/wasm');
      if (cancelled()) return;
      const model = await HolisticLandmarker.createFromOptions(vision, {
        runningMode: 'VIDEO',
        baseOptions: { modelAssetPath: '/api/holistic.task', delegate: 'CPU' },
      });
      if (cancelled()) {
        model.close();
        return;
      }
      current.model = model;
      let last = -1;
      function tick() {
        if (cancelled()) return;
        try {
          if (el.readyState >= 2 && el.currentTime !== last) {
            last = el.currentTime;
            const frame = normalize(
              model.detectForVideo(el, performance.now()),
            );
            setVisible(Boolean(frame && (frame[63] || frame[127])));
            const detected = motion.current?.push(frame, performance.now());
            const active = segment.current;
            if (detected) {
              segment.current = detected.segment;
              setPhase('live');
              setCount(detected.segment.length);
              if (detected.done) void finish();
            } else if (active) {
              const full = active.push(frame);
              setCount(active.length);
              if (full) void finish();
            }
          }
          current.animation = requestAnimationFrame(tick);
        } catch {
          stop();
          report('model');
        }
      }
      setPhase('ready');
      tick();
    } catch (e) {
      if (!cancelled()) {
        stop();
        report(e instanceof Failure ? e.key : 'model');
      }
    }
  }

  function begin(auto = false) {
    setPrediction(undefined);
    setSelected(undefined);
    setCount(0);
    if (auto) {
      motion.current = new Motion();
      setPhase('armed');
      return;
    }
    segment.current = new Segment();
    setPhase('live');
  }
  function choose(index: number) {
    if (!prediction) return;
    const label = prediction.top_k[index].label;
    setWords((list) => [
      ...(selected === undefined ? list : list.slice(0, -1)),
      label,
    ]);
    setSelected(undefined);
    setPhase('ready');
    setPrediction(undefined);
    requestAnimationFrame(() => captureButton.current?.focus());
  }
  function reset() {
    setPrediction(undefined);
    setSelected(undefined);
    setPhase('ready');
    requestAnimationFrame(() => captureButton.current?.focus());
  }
  const locked = phase === 'busy' || phase === 'live' || phase === 'armed';
  return (
    <main className="studio">
      <div className="heading">
        <div>
          <h1>{t.title}</h1>
          <p>{t.guide}</p>
        </div>
        <span className="badge">
          <Hand size={17} />
          {t.tag}
        </span>
      </div>
      <div className="grid">
        <section className="card view">
          <div className="screen">
            <video
              muted
              playsInline
              ref={video}
              aria-label={t.camera}
              hidden={!running}
            />
            <i className="corner" />
            <i className="corner end" />
            <span className={'status ' + phase} role="status">
              {t[phase]}
            </span>
            {!running ? (
              <div className="idle">
                <div className="lens">
                  <Lens size={34} />
                </div>
                <strong>{phase === 'loading' ? t.loading : t.idle}</strong>
              </div>
            ) : (
              <span className="tracking">
                {visible ? t.tracking : t.position}
              </span>
            )}
            {phase === 'live' && (
              <div className="meter">
                <span>
                  {count} / 90 {t.frames}
                </span>
                <progress max={90} value={count} />
              </div>
            )}
          </div>
          <div className="controls">
            {phase === 'off' ? (
              <>
                <label className="consent">
                  <input
                    type="checkbox"
                    checked={agree}
                    onChange={(e) => setAgree(e.target.checked)}
                  />
                  {t.consent}
                </label>
                <button className="primary" disabled={!agree} onClick={start}>
                  <Lens />
                  {t.enable}
                </button>
              </>
            ) : (
              <>
                <button className="secondary" onClick={stop}>
                  <VideoOff />
                  {t.stop}
                </button>
                {phase === 'ready' && (
                  <button className="link" onClick={() => begin(true)}>
                    {t.motion}
                  </button>
                )}
                {running && (
                  <button
                    ref={captureButton}
                    className="primary"
                    disabled={
                      phase === 'busy' ||
                      (phase === 'review' && selected === undefined)
                    }
                    onClick={() => {
                      if (phase === 'live') void finish();
                      else if (phase === 'armed') {
                        motion.current = null;
                        reset();
                      } else begin();
                    }}
                  >
                    {phase === 'live' ? <Square /> : <ScanLine />}
                    {phase === 'live'
                      ? t.finish
                      : phase === 'armed'
                        ? t.cancel
                        : phase === 'busy'
                          ? t.busy
                          : t.start}
                  </button>
                )}
              </>
            )}
          </div>
        </section>
        <section className="card choices">
          <h2>
            <ScanLine />
            {t.choices}
          </h2>
          <p aria-live="polite">
            {prediction
              ? prediction.is_confident
                ? t.accepted
                : t.unsure
              : phase === 'busy'
                ? t.busy
                : t.empty}
          </p>
          {prediction ? (
            <>
              {prediction.top_k.map((item, i) => (
                <button
                  key={item.label}
                  ref={i === 0 ? firstChoice : null}
                  onClick={() => choose(i)}
                  className={'match ' + (selected === i ? 'picked' : '')}
                >
                  <span>{selected === i ? <Check /> : i + 1}</span>
                  <b lang="en">{item.label}</b>
                  <small>{(item.confidence * 100).toFixed(1)}%</small>
                </button>
              ))}
              <button
                className="link"
                onClick={() => {
                  if (selected !== undefined)
                    setWords((list) => list.slice(0, -1));
                  reset();
                }}
              >
                <RotateCcw />
                {t.retry}
              </button>
            </>
          ) : (
            <div className="blank" aria-hidden>
              {[1, 2, 3].map((i) => (
                <div key={i}>
                  <span>{i}</span>
                  <i />
                  <i />
                </div>
              ))}
            </div>
          )}
          <div className="tip">
            <ShieldCheck />
            {t.privacy}
          </div>
        </section>
      </div>
      <section className="card sentence">
        <div>
          <h2>{t.sentence}</h2>
          <button
            className="link"
            disabled={!words.length || locked}
            onClick={() => {
              setWords((list) => list.slice(0, -1));
              if (selected !== undefined) reset();
            }}
          >
            <Undo2 />
            {t.undo}
          </button>
          <button
            className="link"
            disabled={!words.length || locked}
            onClick={() => {
              setWords([]);
              if (selected !== undefined) reset();
            }}
          >
            <Trash2 />
            {t.clear}
          </button>
        </div>
        <p aria-live="polite">
          {words.length
            ? words.map((word, i) => (
                <span lang="en" key={i}>
                  {word}
                </span>
              ))
            : t.sentenceHint}
        </p>
      </section>
      <p className="help">{t.keyboard}</p>
    </main>
  );
}
