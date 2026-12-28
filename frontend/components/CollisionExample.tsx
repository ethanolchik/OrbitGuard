'use client';

import { useEffect, useMemo, useState } from 'react';

import example from '../lib/collisionExample.json';
import type { ConjunctionLink, SatellitePosition } from '../lib/api';
import { GlobeView } from './GlobeView';

type Vec3 = [number, number, number];
type Orbiter = { norad_id: number; name: string; frames: number[][] };

const START_SECONDS = -25 * 60;
const PLAY_SECONDS = 18;
const SAFE_KM = 5; // The planner's minimum safe distance.
const { reroute } = example;
const [iridium, cosmos]: Orbiter[] = example.satellites;
const rerouted: Orbiter = { ...iridium, frames: reroute.frames };

const toPath = (frames: number[][]): Vec3[] => frames.map((f) => [f[0], f[1], f[2]]);
const iridiumPath = toPath(iridium.frames);
const cosmosOrbit = [{ norad_id: cosmos.norad_id, positions_km: toPath(cosmos.frames) }];
const crossing = iridiumPath[-example.first_frame_seconds / example.frame_seconds];
const reroutedPath = reroute.frames.map((f, i) => ({
  t: new Date(Date.parse(example.tca_utc) + (example.first_frame_seconds + i * example.frame_seconds) * 1000).toISOString(),
  position_km: [f[0], f[1], f[2]] as Vec3,
}));

const link: ConjunctionLink = {
  event_id: 0,
  defended_norad_id: iridium.norad_id,
  intruder_norad_id: cosmos.norad_id,
  risk_tier: 'High',
  miss_distance_km: example.miss_distance_km,
};
const links = [link];
const NO_PATH: typeof reroutedPath = [];

// Cubic Hermite between frames, using velocity, keeps the distance readout accurate.
function stateAt(sat: Orbiter, seconds: number): SatellitePosition {
  const h = example.frame_seconds;
  const at = (seconds - example.first_frame_seconds) / h;
  const i = Math.max(0, Math.min(sat.frames.length - 2, Math.floor(at)));
  const u = at - i;
  const [a, b] = [sat.frames[i], sat.frames[i + 1]];
  const position = [0, 1, 2].map(
    (k) =>
      (2 * u ** 3 - 3 * u ** 2 + 1) * a[k] +
      (u ** 3 - 2 * u ** 2 + u) * h * a[k + 3] +
      (3 * u ** 2 - 2 * u ** 3) * b[k] +
      (u ** 3 - u ** 2) * h * b[k + 3]
  ) as Vec3;
  const velocity = [3, 4, 5].map((k) => a[k] + (b[k] - a[k]) * u) as Vec3;
  return { norad_id: sat.norad_id, name: sat.name, position_km: position, velocity_kms: velocity, risk_tier: 'High' };
}

const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const unit = (a: Vec3) => a.map((v) => v / Math.hypot(...a)) as Vec3;
const cross = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];

// Directions seen from above the crossing, oriented like the globe, which draws
// the sky mirrored (it swaps two axes).
const up = unit(crossing);
const across = unit(cross([0, 0, 1], up));
const along = cross(up, across);
const flatten = (vector: Vec3): [number, number] => [-dot(vector, across), -dot(vector, along)];
const minus = (a: Vec3, b: Vec3) => a.map((v, k) => v - b[k]) as Vec3;

const VIEW_KM = 12;

/** A view locked on Iridium 33, 24 km across, that Cosmos 2251 flies into. */
function FollowView({ satellites, distance, avoided, finished }: {
  satellites: SatellitePosition[];
  distance: number;
  avoided: boolean;
  finished: boolean;
}) {
  const [first, second] = satellites;
  const [x, y] = flatten(minus(second.position_km, first.position_km));
  const [vx, vy] = flatten(minus(second.velocity_kms, first.velocity_kms));
  const speed = Math.hypot(vx, vy);
  const [hx, hy] = [vx / speed, vy / speed];
  const inView = Math.max(Math.abs(x), Math.abs(y)) < VIEW_KM;
  // While Cosmos is out of view, an arrow on the edge shows where it is coming from.
  const edge = (VIEW_KM - 1.6) / Math.max(Math.abs(x), Math.abs(y));
  const angle = (Math.atan2(-y, -x) * 180) / Math.PI;
  const colour = avoided ? '#66bb6a' : '#7ad6ff';

  return (
    <figure className="example-follow">
      <figcaption>Following <b style={{ color: colour }}>Iridium 33</b></figcaption>
      <svg viewBox={`${-VIEW_KM} ${-VIEW_KM} ${2 * VIEW_KM} ${2 * VIEW_KM}`} aria-hidden="true">
        <circle r={SAFE_KM} fill="rgba(255,255,255,0.04)" stroke="#93abc2" strokeWidth={0.12} strokeDasharray="0.5 0.4" />
        <text y={SAFE_KM + 1.7} fill="#93abc2" fontSize={1.25} textAnchor="middle">{SAFE_KM} km safe distance</text>
        {inView ? (
          <>
            <line x1={x} y1={y} x2={x - hx * 40} y2={y - hy * 40} stroke="#ff8a8a" strokeWidth={0.2} opacity={0.6} />
            <line x1={0} y1={0} x2={x} y2={y} stroke="#fff" strokeWidth={0.16} />
            <circle cx={x} cy={y} r={0.7} fill="#ff8a8a" />
          </>
        ) : (
          <path d="M1.4 0 L-1.2 -0.9 L-0.5 0 L-1.2 0.9 Z" fill="#ff8a8a" transform={`translate(${x * edge} ${y * edge}) rotate(${angle})`} />
        )}
        <circle r={0.7} fill={colour} />
      </svg>
      <strong>{formatDistance(distance)}</strong>
      <span>{finished ? 'at closest approach' : <>to <b className="cosmos">Cosmos 2251</b></>}</span>
    </figure>
  );
}

// Share of the replay's time left at a given progress. It slows down towards the
// crossing, because Cosmos covers the follow view in about two seconds.
const TAIL = 0.06; // Stops the slow motion fading to a standstill before the end.
const timeLeft = (progress: number) =>
  ((1 - (1 - TAIL) * progress) ** 4 - TAIL ** 4) / (1 - TAIL ** 4);

function formatDistance(km: number): string {
  return km < 100 ? `${km.toFixed(1)} km` : `${Math.round(km).toLocaleString('en-GB')} km`;
}

function formatCountdown(seconds: number): string {
  if (seconds < 10) return `${seconds.toFixed(1)} s`;
  const left = Math.ceil(seconds);
  return `${Math.floor(left / 60)}:${String(left % 60).padStart(2, '0')}`;
}

const formatOdds = (chance: number) => `1 in ${Number((1 / chance).toPrecision(2)).toLocaleString('en-GB')}`;

export function CollisionExample({ onClose }: { onClose: () => void }) {
  const [progress, setProgress] = useState(0); // 0 = start of the replay, 1 = closest approach
  const [playing, setPlaying] = useState(false);
  const [avoided, setAvoided] = useState(false);

  const wantsMotion = () => !window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  useEffect(() => {
    if (wantsMotion()) setPlaying(true);
  }, []);

  useEffect(() => {
    if (!playing) return;
    let last: number | null = null;
    let frame = 0;
    const tick = (now: number) => {
      const elapsed = last === null ? 0 : Math.min((now - last) / 1000, 0.5);
      last = now;
      setProgress((p) => Math.min(1, p + elapsed / PLAY_SECONDS));
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [playing]);

  const finished = progress >= 1;
  useEffect(() => {
    if (finished) setPlaying(false);
  }, [finished]);

  const end = avoided ? reroute.tca_offset_seconds : 0;
  const seconds = end - (end - START_SECONDS) * timeLeft(progress);
  const satellites = useMemo(
    () => [stateAt(avoided ? rerouted : iridium, seconds), stateAt(cosmos, seconds)],
    [avoided, seconds]
  );
  const distance = Math.hypot(...satellites[0].position_km.map((v, k) => v - satellites[1].position_km[k]));
  const result = avoided ? reroute : example;

  function togglePlay() {
    if (finished) setProgress(0);
    setPlaying(!playing);
  }

  function toggleReroute() {
    setAvoided(!avoided);
    // Rejoin shortly before Cosmos comes into view, where the difference shows.
    setProgress(wantsMotion() ? 0.65 : 1);
    setPlaying(wantsMotion());
  }

  return (
    <div className="example">
      <div className="example-globe">
        <GlobeView
          satellites={satellites}
          links={links}
          orbitPath={iridiumPath}
          relatedOrbits={cosmosOrbit}
          avoidanceCurrentPath={NO_PATH}
          avoidanceDeviatedPath={avoided ? reroutedPath : NO_PATH}
          selectedId={iridium.norad_id}
          onSelect={() => {}}
          showAtRiskOnly={false}
          focus={crossing}
          impact={finished && !avoided ? crossing : undefined}
          exactPositions
        />
      </div>

      <button className="example-close" onClick={onClose}>← Live satellites</button>
      <FollowView satellites={satellites} distance={distance} avoided={avoided} finished={finished} />

      <section className="example-card" aria-labelledby="example-title">
        <h1 id="example-title">{avoided ? 'How it could have been avoided' : 'The 2009 satellite collision'}</h1>
        {avoided ? (
          <p>
            <b className="cosmos">Cosmos 2251</b> was dead, but <b className="rerouted">Iridium 33</b> could still
            steer. {reroute.direction === 'retrograde' ? 'Slowing it down' : 'Speeding it up'} by just{' '}
            {Math.round(reroute.delta_v_mps * 100)} cm per second, {reroute.burn_lead_hours} hours earlier, would
            have changed when it reached the crossing.
          </p>
        ) : (
          <p>
            On 10 February 2009, <b className="iridium">Iridium 33</b> and <b className="cosmos">Cosmos 2251</b> hit
            each other: the first time two intact satellites had collided by accident. This replays it using orbit
            data from the day before.
          </p>
        )}

        <div className="example-readout">
          <div>
            <span>{finished ? 'Closest approach' : 'Time to closest approach'}</span>
            <strong>
              {finished
                ? new Date(Date.parse(example.tca_utc) + end * 1000).toISOString().slice(11, 19) + ' UTC'
                : formatCountdown(end - seconds)}
            </strong>
          </div>
          <div>
            <span>Predicted miss</span>
            <strong>{result.miss_distance_km.toFixed(1)} km</strong>
          </div>
        </div>

        <div className="example-controls">
          <button onClick={togglePlay}>{playing ? 'Pause' : finished ? 'Replay' : 'Play'}</button>
          <input
            type="range"
            min={0}
            max={1}
            step={0.002}
            value={progress}
            aria-label="Time before closest approach"
            aria-valuetext={finished ? 'Closest approach' : `${formatCountdown(end - seconds)} before closest approach`}
            onChange={(e) => {
              setPlaying(false);
              setProgress(Number(e.target.value));
            }}
          />
        </div>

        <dl>
          <div><dt>Risk</dt><dd><span className={`badge ${result.risk_tier.toLowerCase()}`}>{result.risk_tier}</span></dd></div>
          <div><dt>Closing speed</dt><dd>{example.relative_speed_kms.toFixed(1)} km/s</dd></div>
          <div><dt>Collision chance</dt><dd>{formatOdds(result.pc_foster)}</dd></div>
        </dl>

        <button className="btn-accent example-reroute" onClick={toggleReroute}>
          {avoided ? '← Show what happened' : 'Reroute Iridium 33 →'}
        </button>

        <p className="example-note">
          {avoided
            ? 'Worked out by OrbitGuard’s planner. The estimated chance only halves because public orbit data is imprecise; real operators use better tracking.'
            : 'The prediction was a near miss, but they hit. Public orbit data can be off by a kilometre or more, so any pass this close counts as high risk.'}
        </p>
      </section>
    </div>
  );
}
