import { Bounds, Html, Line, OrbitControls } from '@react-three/drei'
import { Canvas, type ThreeEvent } from '@react-three/fiber'
import { useEffect, useMemo, useState } from 'react'
import * as THREE from 'three'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { useStore } from './store'

const PLATE_M = 0.256 // Bambu build plate, 256 x 256 mm
const BASE = new THREE.Color('#b9b4ac')
const THIN = new THREE.Color('#e0301e')

/** Load a GLB from an object URL; dispose its GPU resources when the URL changes. */
function useGlb(url: string): THREE.Group | null {
  const [scene, setScene] = useState<THREE.Group | null>(null)
  useEffect(() => {
    let live = true
    let loaded: THREE.Group | null = null
    new GLTFLoader().loadAsync(url).then((g) => {
      loaded = g.scene
      if (live) setScene(g.scene)
    })
    return () => {
      live = false
      loaded?.traverse((o) => {
        if (o instanceof THREE.Mesh) {
          o.geometry.dispose()
          ;(Array.isArray(o.material) ? o.material : [o.material]).forEach((m) => m.dispose())
        }
      })
    }
  }, [url])
  return scene
}

const meshes = (root: THREE.Object3D) => {
  const out: THREE.Mesh[] = []
  root.traverse((o) => o instanceof THREE.Mesh && out.push(o))
  return out
}

export function Scene({ kind }: { kind: 'raw' | 'print' | 'parts' }) {
  // before a split, the parts view shows the print mesh, so a click can still add the first part
  const url = useStore((s) => (kind === 'raw' ? s.raw : kind === 'print' ? s.print : (s.parts ?? s.print))!.url)
  const scene = useGlb(url)
  const dark = matchMedia('(prefers-color-scheme: dark)').matches
  return (
    <Canvas camera={{ position: [0.6, 0.5, 0.9], fov: 35, near: 0.001, far: 100 }} dpr={[1, 2]}>
      <color attach="background" args={[dark ? '#1d1b19' : '#f4f2ef']} />
      <hemisphereLight args={['#ffffff', '#6b6660', 1.6]} />
      <directionalLight position={[1, 2, 1.5]} intensity={1.6} />
      <directionalLight position={[-1.5, 0.5, -1]} intensity={0.5} />
      {scene && (
        <Bounds key={url} fit clip observe margin={1.25}>
          {kind === 'raw' && <RawModel scene={scene} />}
          {kind === 'print' && <PrintModel scene={scene} />}
          {kind === 'parts' && <PartsModel scene={scene} />}
          {kind !== 'raw' && <Plate />}
        </Bounds>
      )}
      <OrbitControls makeDefault />
    </Canvas>
  )
}

function RawModel({ scene }: { scene: THREE.Group }) {
  const shaded = useMemo(() => {
    for (const m of meshes(scene)) m.material = new THREE.MeshStandardMaterial({ color: BASE, roughness: 0.7 })
    return scene
  }, [scene])
  return <primitive object={shaded} />
}

/** The print mesh with thin-wall faces in red, and its bounding box in mm. */
function PrintModel({ scene }: { scene: THREE.Group }) {
  const report = useStore((s) => s.report)
  const box = useMemo(() => {
    const thin = report?.thin_wall.face_indices ?? []
    for (const m of meshes(scene)) {
      const g = m.geometry.index ? m.geometry.toNonIndexed() : m.geometry
      if (!g.attributes.normal) g.computeVertexNormals()
      const colors = new Float32Array(g.attributes.position.count * 3)
      for (let i = 0; i < colors.length; i += 3) BASE.toArray(colors, i)
      for (const f of thin) for (let k = 0; k < 3; k++) THIN.toArray(colors, (3 * f + k) * 3)
      g.setAttribute('color', new THREE.BufferAttribute(colors, 3))
      if (g !== m.geometry) m.geometry.dispose()
      m.geometry = g
      m.material = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.7 })
    }
    const b = new THREE.Box3().setFromObject(scene)
    const size = b.getSize(new THREE.Vector3())
    // edges of the real box: a Box3Helper measures as a 2 m cube in <Bounds> and breaks the fit
    const edges = new THREE.EdgesGeometry(new THREE.BoxGeometry(size.x, size.y, size.z))
    return { max: b.max, center: b.getCenter(new THREE.Vector3()), edges }
  }, [scene, report])
  useEffect(() => () => box.edges.dispose(), [box])
  const [x, y, z] = report?.bbox_mm ?? [0, 0, 0]
  return (
    <>
      <primitive object={scene} />
      <lineSegments geometry={box.edges} position={box.center}>
        <lineBasicMaterial color="#c8371e" />
      </lineSegments>
      <Html position={[box.max.x, box.max.y, box.max.z]} className="dims">
        {x.toFixed(1)} × {y.toFixed(1)} × {z.toFixed(1)} mm
      </Html>
    </>
  )
}

function PartsModel({ scene }: { scene: THREE.Group }) {
  const { partInfo, palette, colorMap, selected, hovered, tool, busy, set, runParts } = useStore()
  const partOf = (o: THREE.Object3D): number | undefined => {
    for (let p: THREE.Object3D | null = o; p; p = p.parent) {
      if (typeof p.userData.part_id === 'number') return p.userData.part_id
      const m = /^part_(\d+)$/.exec(p.name)
      if (m) return Number(m[1])
    }
  }
  const parts = useMemo(() => {
    const ms = meshes(scene)
    for (const m of ms) m.material = new THREE.MeshStandardMaterial({ roughness: 0.6 })
    return ms
  }, [scene])
  useEffect(() => {
    const byId = new Map(partInfo.map((p) => [p.id, p]))
    for (const m of parts) {
      const id = partOf(m)
      const info = id === undefined ? undefined : byId.get(id)
      const mat = m.material as THREE.MeshStandardMaterial
      mat.color.set(info ? palette[colorMap[info.color] ?? 0] : BASE)
      const lit = id !== undefined && (id === hovered || selected.includes(id))
      mat.emissive.set(id === hovered ? '#555555' : lit ? '#3a2a20' : '#000000')
    }
  }, [parts, partInfo, palette, colorMap, hovered, selected])

  const click = (e: ThreeEvent<MouseEvent>) => {
    if (e.delta > 4) return // an orbit drag, not a click
    e.stopPropagation()
    if (tool === 'click') {
      if (busy) return
      const p = scene.worldToLocal(e.point.clone()) // GLB coordinates, metres
      runParts([p.x, p.y, p.z])
      return
    }
    const id = partOf(e.object)
    if (id === undefined) return
    const add = e.shiftKey || e.metaKey || e.ctrlKey
    set({
      selected: add ? (selected.includes(id) ? selected.filter((x) => x !== id) : [...selected, id]) : [id],
    })
  }
  return (
    <primitive
      object={scene}
      onClick={click}
      onPointerMove={(e: ThreeEvent<PointerEvent>) => {
        e.stopPropagation()
        const id = partOf(e.object) ?? null
        if (id !== hovered) set({ hovered: id })
      }}
      onPointerOut={() => set({ hovered: null })}
      onPointerMissed={() => tool === 'select' && set({ selected: [] })}
    />
  )
}

function Plate() {
  const h = PLATE_M / 2
  const outline: [number, number, number][] = [
    [-h, 0, -h],
    [h, 0, -h],
    [h, 0, h],
    [-h, 0, h],
    [-h, 0, -h],
  ]
  return (
    <group>
      <gridHelper args={[PLATE_M, 16, '#9a958e', '#cfcac3']} />
      <Line points={outline} color="#c8371e" lineWidth={2} />
    </group>
  )
}
