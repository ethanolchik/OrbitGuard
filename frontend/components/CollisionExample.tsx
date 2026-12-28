'use client';

import { useEffect, useMemo, useState } from 'react';

import example from '../lib/collisionExample.json';
import type { ConjunctionLink, SatellitePosition } from '../lib/api';
import { GlobeView } from './GlobeView';

type Vec3 = [number, number, number];

const START_SECONDS = -25 * 60;
const PLAY_SECONDS = 14;
const [iridium, cosmos] = example.satellites;

const toPath = (frames: number[][]): Vec3[] => frames.map((f) => [f[0], f[1], f[2]]);
const iridiumPath = toPath(iridium.frames);
const cosmosOrbit = [{ norad_id: cosmos.norad_id, positions_km: toPath(cosmos.frames) }];
const impact = iridiumPath[-example.first_frame_seconds / example.frame_seconds];

const link: ConjunctionLink = {
  event_id: 0,
  defended_norad_id: iridium.norad_id,
  intruder_norad_id: cosmos.norad_id,
  risk_tier: 'High',
  miss_distance_km: example.miss_distance_km,
};
const links = [link];

// Cubic Hermite between frames, using velocity, keeps the distance readout accurate.
function stateAt(sat: (typeof example.satellites)[number], seconds: number): SatellitePosition {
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

function formatDistance(km: number): string {
  return km < 10 ? `${km.toFixed(2)} km` : `${Math.round(km).toLocaleString('en-GB')} km`;
}

function formatCountdown(seconds: number): string {
  const left = Math.ceil(-seconds);
  return `${Math.floor(left / 60)}:${String(left % 60).padStart(2, '0')}`;
}

export function CollisionExample({ onClose }: { onClose: () => void }) {
  const [seconds, setSeconds] = useState(START_SECONDS);
  const [playing, setPlaying] = useState(false);

  useEffect(() => {
    if (!window.matchMedia('(prefers-reduced-motion: reduce)').matches) setPlaying(true);
  }, []);

  useEffect(() => {
    if (!playing) return;
    let last: number | null = null;
    let frame = 0;
    const tick = (now: number) => {
      const elapsed = last === null ? 0 : Math.min((now - last) / 1000, 0.1);
      last = now;
      setSeconds((s) => Math.min(0, s + (elapsed * -START_SECONDS) / PLAY_SECONDS));
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [playing]);

  const collided = seconds >= 0;
  useEffect(() => {
    if (collided) setPlaying(false);
  }, [collided]);

  const satellites = useMemo(() => [stateAt(iridium, seconds), stateAt(cosmos, seconds)], [seconds]);
  const distance = Math.hypot(
    ...satellites[0].position_km.map((v, k) => v - satellites[1].position_km[k])
  );

  function togglePlay() {
    if (collided) setSeconds(START_SECONDS);
    setPlaying(!playing);
  }

  return (
    <div className="example">
      <div className="example-globe">
        <GlobeView
          satellites={satellites}
          links={links}
          orbitPath={iridiumPath}
          relatedOrbits={cosmosOrbit}
          avoidanceCurrentPath={[]}
          avoidanceDeviatedPath={[]}
          selectedId={iridium.norad_id}
          onSelect={() => {}}
          showAtRiskOnly={false}
          focus={impact}
          impact={collided ? impact : undefined}
          exactPositions
        />
      </div>

      <button className="example-close" onClick={onClose}>← Live satellites</button>

      <section className="example-card" aria-labelledby="example-title">
        <h1 id="example-title">The 2009 satellite collision</h1>
        <p>
          On 10 February 2009, <b className="iridium">Iridium 33</b> and <b className="cosmos">Cosmos 2251</b> hit
          each other: the first time two intact satellites had collided by accident. This replays it using orbit
          data from the day before.
        </p>

        <div className="example-readout">
          <div>
            <span>{collided ? 'Closest approach' : 'Time to closest approach'}</span>
            <strong>{collided ? example.tca_utc.slice(11, 19) + ' UTC' : formatCountdown(seconds)}</strong>
          </div>
          <div>
            <span>Predicted distance apart</span>
            <strong>{formatDistance(distance)}</strong>
          </div>
        </div>

        <div className="example-controls">
          <button className="btn-accent" onClick={togglePlay}>
            {playing ? 'Pause' : collided ? 'Replay' : 'Play'}
          </button>
          <input
            type="range"
            min={START_SECONDS}
            max={0}
            step={1}
            value={seconds}
            aria-label="Time before closest approach"
            aria-valuetext={collided ? 'Closest approach' : `${formatCountdown(seconds)} before closest approach`}
            onChange={(e) => {
              setPlaying(false);
              setSeconds(Number(e.target.value));
            }}
          />
        </div>

        <dl>
          <div><dt>Risk</dt><dd><span className="badge high">{example.risk_tier}</span></dd></div>
          <div><dt>Predicted miss</dt><dd>{Math.round(example.miss_distance_km * 1000)} m</dd></div>
          <div><dt>Closing speed</dt><dd>{example.relative_speed_kms.toFixed(1)} km/s</dd></div>
          <div><dt>Collision chance</dt><dd>1 in {Number((1 / example.pc_foster).toPrecision(2)).toLocaleString('en-GB')}</dd></div>
        </dl>

        <p className="example-note">
          The prediction was a near miss, but they hit. Public orbit data can be off by a kilometre or more, so any
          pass this close counts as high risk.
        </p>
      </section>
    </div>
  );
}
