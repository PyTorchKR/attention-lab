import { Component, useMemo, type CSSProperties, type ErrorInfo, type ReactNode } from 'react';
import { Canvas } from '@react-three/fiber';
import { Html, OrbitControls } from '@react-three/drei';
import * as THREE from 'three';
import { formatNumber } from '../lib/attentionMath';
import type { Language } from '../data/attentionTechniqueTranslations';

type Props = {
  q: number[][];
  k: number[][];
  v: number[][];
  weights: number[][];
  queryIndex: number;
  tokens: string[];
  language: Language;
};

class WebGLErrorBoundary extends Component<{ children: ReactNode; language: Language }, { failed: boolean }> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  componentDidCatch(_error: Error, _info: ErrorInfo) {
    // The 2D matrix beside this view remains the complete fallback.
  }

  render() {
    if (this.state.failed) {
      return <div className="vector-space-fallback">{this.props.language === 'ko' ? '이 브라우저에서는 3D 보기를 사용할 수 없습니다. 수치 행렬은 계속 사용할 수 있습니다.' : 'The 3D view is unavailable in this browser. The numeric matrix remains available.'}</div>;
    }
    return this.props.children;
  }
}

function VectorArrow({
  vector,
  color,
  label,
  weight,
  lengthScale = 1
}: {
  vector: number[];
  color: string;
  label: string;
  weight?: number;
  lengthScale?: number;
}) {
  const { arrow, labelPosition } = useMemo(() => {
    const raw = new THREE.Vector3(vector[0], vector[1], vector[2]);
    const magnitude = Math.max(raw.length(), 0.001);
    const direction = raw.clone().normalize();
    const length = Math.min(2.8, 1.1 + magnitude * 0.9) * lengthScale;
    const helper = new THREE.ArrowHelper(direction, new THREE.Vector3(0, 0, 0), length, color, 0.22, 0.11);
    const lineMaterial = helper.line.material as THREE.LineBasicMaterial;
    const coneMaterial = helper.cone.material as THREE.MeshBasicMaterial;
    const opacity = weight === undefined ? 0.96 : Math.max(0.24, Math.min(1, weight * 2.4));
    lineMaterial.transparent = true;
    lineMaterial.opacity = opacity;
    coneMaterial.transparent = true;
    coneMaterial.opacity = opacity;
    return {
      arrow: helper,
      labelPosition: direction.multiplyScalar(length + 0.22).toArray() as [number, number, number]
    };
  }, [vector, color, weight, lengthScale]);

  return (
    <group>
      <primitive object={arrow} />
      <Html position={labelPosition} center distanceFactor={8}>
        <span className="vector-label" style={{ '--vector-color': color } as CSSProperties}>
          {label}{weight === undefined ? '' : ` · ${formatNumber(weight)}`}
        </span>
      </Html>
    </group>
  );
}

function Scene({ q, k, v, weights, queryIndex, tokens }: Props) {
  const keyColors = ['#48b9b9', '#009999', '#6bc9c9', '#087f7f'];
  const valueIndices = [...weights[queryIndex].keys()]
    .sort((left, right) => Math.abs(weights[queryIndex][right]) - Math.abs(weights[queryIndex][left]))
    .slice(0, 2);
  return (
    <>
      <color attach="background" args={['#171717']} />
      <fog attach="fog" args={['#171717', 7, 12]} />
      <ambientLight intensity={1.4} />
      <pointLight position={[3, 5, 4]} intensity={10} color="#ee4c2c" />
      <gridHelper args={[8, 8, '#575757', '#2d2d2d']} position={[0, -0.02, 0]} />
      <axesHelper args={[1.25]} />
      <mesh>
        <sphereGeometry args={[0.075, 24, 24]} />
        <meshStandardMaterial color="#f6f4eb" emissive="#f6f4eb" emissiveIntensity={0.3} />
      </mesh>
      {k.map((vector, index) => (
        <VectorArrow
          key={`k-${index}`}
          vector={vector}
          color={keyColors[index]}
          label={`K · ${tokens[index]}`}
          weight={weights[queryIndex][index]}
        />
      ))}
      {valueIndices.map((index) => (
        <VectorArrow
          key={`v-${index}`}
          vector={v[index].map((value) => value * weights[queryIndex][index])}
          color="#f08a72"
          label={`αV · ${tokens[index]}`}
          weight={Math.abs(weights[queryIndex][index])}
          lengthScale={0.84}
        />
      ))}
      <VectorArrow vector={q[queryIndex]} color="#ee4c2c" label={`Q · ${tokens[queryIndex]}`} lengthScale={1.12} />
      <OrbitControls makeDefault enablePan={false} minDistance={4} maxDistance={9} />
    </>
  );
}

export default function VectorSpace3D(props: Props) {
  const caption = props.language === 'ko' ? '청록 K · 주황 αV · 드래그하여 회전' : 'Teal K · orange αV · drag to rotate';
  return (
    <WebGLErrorBoundary language={props.language}>
      <div className="vector-space-3d">
        <div className="vector-space-3d__caption">
          <span>3D Q · K · WEIGHTED V</span>
          <small>{caption}</small>
        </div>
        <Canvas
          frameloop="demand"
          dpr={[1, 1.5]}
          camera={{ position: [4.6, 3.3, 5.2], fov: 42, near: 0.1, far: 40 }}
          gl={{ antialias: true, powerPreference: 'high-performance' }}
        >
          <Scene {...props} />
        </Canvas>
      </div>
    </WebGLErrorBoundary>
  );
}
