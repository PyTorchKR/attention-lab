import { Component, useMemo, type CSSProperties, type ErrorInfo, type ReactNode } from 'react';
import { Canvas } from '@react-three/fiber';
import { Html, OrbitControls } from '@react-three/drei';
import * as THREE from 'three';
import { demoTokens, formatNumber } from '../lib/attentionMath';

type Props = {
  q: number[][];
  k: number[][];
  weights: number[][];
  queryIndex: number;
};

class WebGLErrorBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  componentDidCatch(_error: Error, _info: ErrorInfo) {
    // The 2D matrix beside this view remains the complete fallback.
  }

  render() {
    if (this.state.failed) {
      return <div className="vector-space-fallback">이 브라우저에서는 3D 보기를 사용할 수 없습니다. 오른쪽 수치 행렬은 그대로 사용할 수 있습니다.</div>;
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

function Scene({ q, k, weights, queryIndex }: Props) {
  const colors = ['#77e6ff', '#ff9268', '#b99cff', '#55d6a8'];
  return (
    <>
      <color attach="background" args={['#10140e']} />
      <fog attach="fog" args={['#10140e', 7, 12]} />
      <ambientLight intensity={1.4} />
      <pointLight position={[3, 5, 4]} intensity={10} color="#d5ff4f" />
      <gridHelper args={[8, 8, '#475038', '#252b20']} position={[0, -0.02, 0]} />
      <axesHelper args={[1.25]} />
      <mesh>
        <sphereGeometry args={[0.075, 24, 24]} />
        <meshStandardMaterial color="#f6f4eb" emissive="#f6f4eb" emissiveIntensity={0.3} />
      </mesh>
      {k.map((vector, index) => (
        <VectorArrow
          key={`k-${index}`}
          vector={vector}
          color={colors[index]}
          label={`K · ${demoTokens[index]}`}
          weight={weights[queryIndex][index]}
        />
      ))}
      <VectorArrow vector={q[queryIndex]} color="#d5ff4f" label={`Q · ${demoTokens[queryIndex]}`} lengthScale={1.12} />
      <OrbitControls makeDefault enablePan={false} minDistance={4} maxDistance={9} />
    </>
  );
}

export default function VectorSpace3D(props: Props) {
  return (
    <WebGLErrorBoundary>
      <div className="vector-space-3d">
        <div className="vector-space-3d__caption">
          <span>3D VECTOR SPACE</span>
          <small>드래그 회전 · 휠 확대</small>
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
