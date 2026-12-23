/*
 * Copyright (c) 2024, Oracle and/or its affiliates. All rights reserved.
 * DO NOT ALTER OR REMOVE COPYRIGHT NOTICES OR THIS FILE HEADER.
 *
 * This code is free software; you can redistribute it and/or modify it
 * under the terms of the GNU General Public License version 2 only, as
 * published by the Free Software Foundation.  Oracle designates this
 * particular file as subject to the "Classpath" exception as provided
 * by Oracle in the LICENSE file that accompanied this code.
 *
 * This code is distributed in the hope that it will be useful, but WITHOUT
 * ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
 * FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
 * version 2 for more details (a copy is included in the LICENSE file that
 * accompanied this code).
 *
 * You should have received a copy of the GNU General Public License version
 * 2 along with this work; if not, write to the Free Software Foundation,
 * Inc., 51 Franklin St, Fifth Floor, Boston, MA 02110-1301 USA.
 *
 * Please contact Oracle, 500 Oracle Parkway, Redwood Shores, CA 94065 USA
 * or visit www.oracle.com if you need additional information or have any
 * questions.
 */
package shade.shaders;

import hat.Accelerator;
import hat.ComputeContext;
import hat.Accelerator.Compute;

import static hat.KernelContext.*;
import hat.NDRange;
import hat.backend.Backend;
import hat.buffer.F32Array;
import hat.types.F32;
import hat.types.mat2;
import hat.types.mat3;
import hat.types.vec2;
import hat.types.vec3;
import hat.types.vec4;
import jdk.incubator.code.Reflect;
import optkl.ifacemapper.MappableIface;
import hat.buffer.Uniforms;
import shade.ShaderViewer;
import java.lang.invoke.MethodHandles;

import static hat.types.F32.abs;
import static hat.types.F32.cos;
import static hat.types.F32.fract;
import static hat.types.F32.max;
import static hat.types.F32.min;
import static hat.types.F32.mix;
import static hat.types.F32.pow;
import static hat.types.F32.sin;
import static hat.types.F32.smoothstep;
import static hat.types.mat2.mat2;
import static hat.types.mat3.mat3;
import static hat.types.vec2.add;
import static hat.types.vec2.cos;
import static hat.types.vec2.div;
import static hat.types.vec2.dot;
import static hat.types.vec2.length;
import static hat.types.vec2.mul;
import static hat.types.vec2.sin;
import static hat.types.vec2.sub;
import static hat.types.vec2.vec2;
import static hat.types.vec3.add;
import static hat.types.vec3.div;
import static hat.types.vec3.dot;
import static hat.types.vec3.mix;
import static hat.types.vec3.mul;
import static hat.types.vec3.normalize;
import static hat.types.vec3.reflect;
import static hat.types.vec3.sub;
import static hat.types.vec3.vec3;

/*
/*
 * "Seascape" by Alexander Alekseev aka TDM - 2014
 * License Creative Commons Attribution-NonCommercial-ShareAlike 3.0 Unported License.
 * Contact: tdmaav@gmail.com
 *

const int NUM_STEPS = 32;
const float PI             = 3.141592;
const float EPSILON      = 1e-3;
#define EPSILON_NRM (0.1 / iResolution.x)
//#define AA

// sea
const int ITER_GEOMETRY = 3;
const int ITER_FRAGMENT = 5;
const float SEA_HEIGHT = 0.6;
const float SEA_CHOPPY = 4.0;
const float SEA_SPEED = 0.8;
const float SEA_FREQ = 0.16;
const vec3 SEA_BASE = vec3(0.0,0.09,0.18);
const vec3 SEA_WATER_COLOR = vec3(0.8,0.9,0.6)*0.6;
#define SEA_TIME (1.0 + iTime * SEA_SPEED)
const mat2 octave_m = mat2(1.6,1.2,-1.2,1.6);

// math
mat3 fromEuler(vec3 ang) {
    vec2 a1 = vec2(sin(ang.x),cos(ang.x));
    vec2 a2 = vec2(sin(ang.y),cos(ang.y));
    vec2 a3 = vec2(sin(ang.z),cos(ang.z));
    mat3 m;
    m[0] = vec3(a1.y*a3.y+a1.x*a2.x*a3.x,a1.y*a2.x*a3.x+a3.y*a1.x,-a2.y*a3.x);
    m[1] = vec3(-a2.y*a1.x,a1.y*a2.y,a2.x);
    m[2] = vec3(a3.y*a1.x*a2.x+a1.y*a3.x,a1.x*a3.x-a1.y*a3.y*a2.x,a2.y*a3.y);
    return m;
}
float hash( vec2 p ) {
    float h = dot(p,vec2(127.1,311.7));
    return fract(sin(h)*43758.5453123);
}
float noise( in vec2 p ) {
    vec2 i = floor( p );
    vec2 f = fract( p );
    vec2 u = f*f*(3.0-2.0*f);
    return -1.0+2.0*mix(
                    mix( hash( i + vec2(0.0,0.0) ),hash( i + vec2(1.0,0.0) ), u.x),
                    mix( hash( i + vec2(0.0,1.0) ),hash( i + vec2(1.0,1.0) ), u.x),
                     u.y);

}

// lighting
float diffuse(vec3 n,vec3 l,float p) {
    return pow(dot(n,l) * 0.4 + 0.6,p);
}
float specular(vec3 n,vec3 l,vec3 e,float s) {
    float nrm = (s + 8.0) / (PI * 8.0);
    return pow(max(dot(reflect(e,n),l),0.0),s) * nrm;
}

// sky
vec3 getSkyColor(vec3 e) {
    e.y = (max(e.y,0.0)*0.8+0.2)*0.8;
    return vec3(pow(1.0-e.y,2.0), 1.0-e.y, 0.6+(1.0-e.y)*0.4) * 1.1;
}

// sea
float sea_octave(vec2 uv, float choppy) {
    uv += noise(uv);
    vec2 wv = 1.0-abs(sin(uv));
    vec2 swv = abs(cos(uv));
    wv = mix(wv,swv,wv);
    return pow(1.0-pow(wv.x * wv.y,0.65),choppy);
}

float map(vec3 p) {
    float freq = SEA_FREQ;
    float amp = SEA_HEIGHT;
    float choppy = SEA_CHOPPY;
    vec2 uv = p.xz;
     uv.x *= 0.75;


    float d, h = 0.0;
    for(int i = 0; i < ITER_GEOMETRY; i++) {
        d = sea_octave((uv+SEA_TIME)*freq,choppy);
        d += sea_octave((uv-SEA_TIME)*freq,choppy);
        h += d * amp;
        uv *= octave_m;
        freq *= 1.9;
        amp *= 0.22;

        choppy = mix(choppy,1.0,0.2);
    }
    return p.y - h;
}

float map_detailed(vec3 p) {
    float freq = SEA_FREQ;
    float amp = SEA_HEIGHT;
    float choppy = SEA_CHOPPY;
    vec2 uv = p.xz;
     uv.x *= 0.75;

    float d, h = 0.0;
    for(int i = 0; i < ITER_FRAGMENT; i++) {
        d = sea_octave((uv+SEA_TIME)*freq,choppy);
        d += sea_octave((uv-SEA_TIME)*freq,choppy);
        h += d * amp;
        uv *= octave_m;
         freq *= 1.9;
          amp *= 0.22;


        choppy = mix(choppy,1.0,0.2);
    }
    return p.y - h;
}

vec3 getSeaColor(vec3 p, vec3 n, vec3 l, vec3 eye, vec3 dist) {
    float fresnel = clamp(1.0 - dot(n, -eye), 0.0, 1.0);
    fresnel = min(fresnel * fresnel * fresnel, 0.5);

    vec3 reflected = getSkyColor(reflect(eye, n));
    vec3 refracted = SEA_BASE + diffuse(n, l, 80.0) * SEA_WATER_COLOR * 0.12;

    vec3 color = mix(refracted, reflected, fresnel);

    float atten = max(1.0 - dot(dist, dist) * 0.001, 0.0);
    color += SEA_WATER_COLOR * (p.y - SEA_HEIGHT) * 0.18 * atten;

    color += specular(n, l, eye, 600.0 * inversesqrt(dot(dist,dist)));

    return color;
}

// tracing
vec3 getNormal(vec3 p, float eps) {
    vec3 n;
    n.y = map_detailed(p);
    n.x = map_detailed(vec3(p.x+eps,p.y,p.z)) - n.y;
    n.z = map_detailed(vec3(p.x,p.y,p.z+eps)) - n.y;
    n.y = eps;
    return normalize(n);
}

float heightMapTracing(vec3 ori, vec3 dir, out vec3 p) {
    float tm = 0.0;
    float tx = 1000.0;
    float hx = map(ori + dir * tx);
    if(hx > 0.0) {
        p = ori + dir * tx;
        return tx;
    }
    float hm = map(ori);
    for(int i = 0; i < NUM_STEPS; i++) {
        float tmid = mix(tm, tx, hm / (hm - hx));
        p = ori + dir * tmid;
        float hmid = map(p);
        if(hmid < 0.0) {
            tx = tmid;
            hx = hmid;
        } else {
            tm = tmid;
            hm = hmid;
        }
        if(abs(hmid) < EPSILON) break;
    }
    return mix(tm, tx, hm / (hm - hx));
}

vec3 getPixel(in vec2 coord, float time) {
    vec2 uv = coord / iResolution.xy;
    uv = uv * 2.0 - 1.0;
    uv.x *= iResolution.x / iResolution.y;

    // ray
    vec3 ang = vec3(sin(time*3.0)*0.1,sin(time)*0.2+0.3,time);
    vec3 ori = vec3(0.0,3.5,time*5.0);
    vec3 dir = normalize(vec3(uv.xy,-2.0));
     dir.z += length(uv) * 0.14;

    dir = normalize(dir) * fromEuler(ang);

    // tracing
    vec3 p;
    heightMapTracing(ori,dir,p);
    vec3 dist = p - ori;
    vec3 n = getNormal(p, dot(dist,dist) * EPSILON_NRM);
    vec3 light = normalize(vec3(0.0,1.0,0.8));

    // color
    return mix(
            getSkyColor(dir),
            getSeaColor(p,n,light,dir,dist),
            pow(smoothstep(0.0,-0.02,dir.y),0.2));
}

// main
void mainImage( out vec4 fragColor, in vec2 fragCoord ) {
    float time = iTime * 0.3 + iMouse.x*0.01;

#ifdef AA
    vec3 color = vec3(0.0);
    for(int i = -1; i <= 1; i++) {
        for(int j = -1; j <= 1; j++) {
            vec2 uv = fragCoord+vec2(i,j)/3.0;
            color += getPixel(uv, time);
        }
    }
    color /= 9.0;
#else
    vec3 color = getPixel(fragCoord, time);
#endif

            // post
            fragColor = vec4(pow(color,vec3(0.65)), 1.0);
}
*/

//https://www.shadertoy.com/view/MdXyzX
public class SeaScapeShader  {

    static final int NUM_STEPS = 32;
    static final float EPSILON = 1e-3f;
    private static final float HASH_TRIG_LIMIT = 4096.0f;

    // sea
    final  static public int ITER_GEOMETRY = 3;
    final   static public int ITER_FRAGMENT = 5;
    final  static public  float SEA_HEIGHT = 0.6f;
    final  static public  float SEA_CHOPPY = 4.0f;
    final  static public  float SEA_SPEED = 0.8f;
    final   static public float SEA_FREQ = 0.16f;

    @Reflect public static float SEA_TIME(float ftime){
        return 1.0f + ftime * SEA_SPEED;
    }

    @Reflect
    static vec2 stableSinCos(float angle) {
        // A one-ULP difference can select a different wave intersection. Share
        // the FP32 approximation while its range reduction stays accurate.
        if (abs(angle) <= HASH_TRIG_LIMIT) {
            return vec2(ShaderMath.hashTrig(angle, 0), ShaderMath.hashTrig(angle, 1));
        }
        if (abs(angle) <= 0x1.0p20f) {
            float scaled = angle * 0.6366197723675814f;
            int quadrant = (int) (scaled + (scaled < 0.0f ? -0.5f : 0.5f));
            // Split the quadrant so both products with the leading pi/2 term
            // are exact. The positive correction cancels the leading term's excess.
            int high = quadrant & 0xffff_ff00;
            int low = quadrant - high;
            final float piOverTwoHigh = 1.57080078125f;
            float reduced = ((angle - high * piOverTwoHigh) - low * piOverTwoHigh)
                    + quadrant * 0.0000044544551033807687f;
            return vec2(ShaderMath.hashTrig(reduced, quadrant), ShaderMath.hashTrig(reduced, quadrant + 1));
        }
        return vec2(sin(angle), cos(angle));
    }

    @Reflect
    public static  mat3 fromEuler(vec3 ang) {
        vec2 a1 = stableSinCos(ang.x());
        vec2 a2 = stableSinCos(ang.y());
        vec2 a3 = stableSinCos(ang.z());

        vec3 m_0 = vec3(a1.y() * a3.y() + a1.x() * a2.x() * a3.x(), a1.y() * a2.x() * a3.x() + a3.y() * a1.x(), -a2.y() * a3.x());
        vec3 m_1 = vec3(-a2.y() * a1.x(), a1.y() * a2.y(), a2.x());
        vec3 m_2 = vec3(a3.y() * a1.x() * a2.x() + a1.y() * a3.x(), a1.x() * a3.x() - a1.y() * a3.y() * a2.x(), a2.y() * a3.y());
        mat3 m = mat3(
                m_0.x(), m_0.y(), m_0.z(),  // row maj I think
                m_1.x(), m_1.y(), m_1.z(),
                m_2.x(), m_2.y(), m_2.z()

             //   m_0.x(), m_1.x(), m_2.x(),// column maj I think
              //  m_0.y(), m_1.y(), m_2.y(),
              //  m_0.z(), m_1.z(), m_2.z()
        );
        return m;
    }
    @Reflect
    public static float hash(vec2 p) {
        return hash(p.x(), p.y());
    }

    @Reflect
    static float hash(float x, float y) {
        // The lattice hash uses the low 32 bits of each product. Widen the
        // signed products to avoid overflow in generated code, then narrow
        // immediately so the device compiler can use 32-bit instructions.
        int h = (int) ((long) (int) x * 0x1f123bb5L + (long) (int) y * 0x5f356495L);
        h = (int) ((long) (h ^ ((h >> 16) & 0xffff)) * 0x85ebca6b);
        h = (int) ((long) (h ^ ((h >> 13) & 0x7ffff)) * 0xc2b2ae35);
        h ^= (h >> 16) & 0xffff;
        return (float) ((h >> 8) & 0xffffff) * 0x1.0p-24f;
    }

    @Reflect
    public static float noise(vec2 p) {
        return noise(p.x(), p.y());
    }

    @Reflect
    static float noise(float x, float y) {
        float floorX = F32.floor(x);
        float floorY = F32.floor(y);
        float fractionX = x - floorX;
        float fractionY = y - floorY;
        float weightX = fractionX * (fractionX * (3.0f - 2.0f * fractionX));
        float weightY = fractionY * (fractionY * (3.0f - 2.0f * fractionY));
        float bottom = mix(hash(floorX, floorY), hash(floorX + 1.0f, floorY), weightX);
        float top = mix(hash(floorX, floorY + 1.0f), hash(floorX + 1.0f, floorY + 1.0f), weightX);
        return -1.0f + 2.0f * mix(bottom, top, weightY);
    }


    @Reflect public static   float diffuse(vec3 n, vec3 l, float p) {
        return pow(dot(n, l) * 0.4f + 0.6f, p);
    }

    @Reflect public static  float specular(vec3 n, vec3 l, vec3 e, float s) {
        float nrm = (s + 8.0f) / (F32.PI * 8.0f);
        return pow(max(dot(reflect(e, n), l), 0.0f), s) * nrm;
    }

    @Reflect public static  vec3 getSkyColor(vec3 e) {
        var ey = max(e.y(), 0.0f) * 0.8f + 0.2f*.8f;
        e = vec3(e.x(), ey, e.z());
        return vec3.mul(
                vec3(F32.pow(1.0f - e.y(), 2.0f), 1.0f - e.y(), 0.6f + (1.0f - e.y()) * 0.4f),
                1.1f
        );
    }


    @Reflect
    public static float sea_octave(vec2 uv, float choppy) {
        return waveOctave(uv.x(), uv.y(), choppy, false);
    }

    @Reflect
    static float waveOctave(float x, float y, float choppy, boolean offset) {
        float perturbation = noise(x, y);
        float wave = waveComponent(x + perturbation) * waveComponent(y + perturbation);
        float base = 1.0f - wavePowerWithLog(wave, 0.65f, offset);
        return wavePowerWithLog(base, choppy, offset);
    }

    @Reflect
    static float waveComponent(float angle) {
        float sine;
        float cosine;
        if (abs(angle) <= HASH_TRIG_LIMIT) {
            sine = ShaderMath.hashTrig(angle, 0);
            cosine = ShaderMath.hashTrig(angle, 1);
        } else {
            vec2 trig = stableSinCos(angle);
            sine = trig.x();
            cosine = trig.y();
        }
        float crest = 1.0f - abs(sine);
        return mix(crest, abs(cosine), crest);
    }

    @Reflect
    static float wavePower(float base, float power) {
        return wavePowerWithLog(base, power, false);
    }

    @Reflect
    static float wavePowerWithLog(float base, float power, boolean offset) {
        // The wave maps use bases in [0, 1] and exponents in [0.65, 4].
        // Sharing the approximation keeps both the ray march and the small
        // height differences used for normals consistent across backends.
        if (base < 0x1.0p-56f) {
            return 0.0f;
        }
        // The cutoff leaves a positive normal float. Set its biased exponent
        // to 126 to put the mantissa in [1/2, 1) without changing its bits.
        int bits = F32.toRawIntBits(base);
        int baseExponent = (bits >> 23) - 126;
        base = F32.fromIntBits((bits & 0x007f_ffff) | 0x3f00_0000);
        // Keep the polynomial's argument in [sqrt(1/2), sqrt(2)].
        if (base < 0.70710677f) {
            base *= 2.0f;
            baseExponent -= 1;
        }

        float logMantissa;
        if (offset) {
            logMantissa = offsetLog2(base);
        } else {
            // log2(base) = 2/ln(2) * atanh((base-1)/(base+1)).
            float u = (base - 1.0f) / (base + 1.0f);
            float u2 = u * u;
            logMantissa = (2.8853900817779268f * u) * (1.0f + u2 * (1.0f / 3.0f
                    + u2 * (1.0f / 5.0f + u2 * (1.0f / 7.0f + u2 * (1.0f / 9.0f)))));
        }
        float logPower = power * (baseExponent + logMantissa);
        int exponent = (int) (logPower - 0.5f);
        float x = (logPower - exponent) * 0.6931471805599453f;
        // Taylor expansion of exp(x) for |x| <= ln(2)/2.
        float result = 1.0f + x * (1.0f + x * (0.5f + x * (1.0f / 6.0f
                + x * (1.0f / 24.0f + x * (1.0f / 120.0f + x * (1.0f / 720.0f
                + x * (1.0f / 5040.0f)))))));
        int scale = -exponent;
        if (scale >= 126) {
            // Such small powers contribute no representable change to the wave height.
            return 0.0f;
        }
        // A zero fraction and biased exponent 127 - scale encode 2^-scale.
        return result * F32.fromIntBits((127 - scale) << 23);
    }

    @Reflect
    static float offsetLog2(float mantissa) {
        // Approximate log2(1 + delta) / delta on the normalized mantissa
        // interval [sqrt(1/2), sqrt(2)] so offset samples avoid division.
        float delta = mantissa - 1.0f;
        float polynomial = 0.12310968467f;
        polynomial = -0.20586188051f + delta * polynomial;
        polynomial = 0.21607822552f + delta * polynomial;
        polynomial = -0.23916988140f + delta * polynomial;
        polynomial = 0.28790326092f + delta * polynomial;
        polynomial = -0.36069326814f + delta * polynomial;
        polynomial = 0.48091075346f + delta * polynomial;
        polynomial = -0.72134746825f + delta * polynomial;
        polynomial = 1.4426950036f + delta * polynomial;
        return delta * polynomial;
    }


    @Reflect
    public static float map(float ftime, vec3 p) {
        return p.y() - waveHeight(SEA_TIME(ftime), p, 0.0f, 0, ITER_GEOMETRY);
    }

    @Reflect
    public static float map_detailed(float ftime, vec3 p) {
        return p.y() - waveHeight(SEA_TIME(ftime), p, 0.0f, 0, ITER_FRAGMENT);
    }

    @Reflect
    static float waveHeight(float waveTime, vec3 point, float height, int firstOctave, int endOctave) {
        mat2 octaveTransform = mat2(1.6f, 1.2f, -1.2f, 1.6f);
        float frequency = SEA_FREQ;
        float amplitude = SEA_HEIGHT;
        float choppy = SEA_CHOPPY;
        vec2 uv = vec2(point.x() * 0.75f, point.z());

        // The carried height already includes the skipped octaves. Advance
        // their parameters in the original order to preserve FP32 rounding.
        for (int i = 0; i < firstOctave; i++) {
            uv = mul(uv, octaveTransform);
            frequency *= 1.9f;
            amplitude *= 0.22f;
            choppy = mix(choppy, 1.0f, 0.2f);
        }
        for (int i = firstOctave; i < endOctave; i++) {
            float wave = sea_octave(mul(add(uv, waveTime), frequency), choppy);
            wave += sea_octave(mul(sub(uv, waveTime), frequency), choppy);
            height += wave * amplitude;
            uv = mul(uv, octaveTransform);
            frequency *= 1.9f;
            amplitude *= 0.22f;
            choppy = mix(choppy, 1.0f, 0.2f);
        }
        return height;
    }

    @Reflect public static vec3 getSeaColor(vec3 p, vec3 n, vec3 l, vec3 eye, vec3 dist) {
        vec3 SEA_BASE = vec3(0.0f, 0.09f, 0.18f);
        vec3 SEA_WATER_COLOR = mul(vec3(0.8f, 0.9f, 0.6f), 0.6f);


        float fresnel = F32.clamp(1.0f - vec3.dot(n, mul(-1f,eye)), 0.0f, 1.0f);
        fresnel = min(fresnel * fresnel * fresnel, 0.5f);

        vec3 reflected = getSkyColor(reflect(eye, n));
        vec3 refracted = add(SEA_BASE, mul(mul(diffuse(n, l, 80.0f), SEA_WATER_COLOR), 0.12f));

        vec3 color = mix(refracted, reflected, fresnel);

        float atten = max(1.0f - dot(dist, dist) * 0.001f, 0.0f);
        color = add(color, mul(mul(SEA_WATER_COLOR, (p.y() - SEA_HEIGHT)), 0.18f * atten));

        color = add(color, specular(n, l, eye, 600.0f * F32.inversesqrt(dot(dist, dist))));

        return color;
    }


    @Reflect
    public static vec3 getNormal(float ftime, vec3 p, float eps) {
        return normalFromCenter(SEA_TIME(ftime), p, eps, map_detailed(ftime, p));
    }

    @Reflect
    static vec3 normalFromCenter(float waveTime, vec3 point, float epsilon, float centerResidual) {
        vec3 offsetX = vec3(point.x() + epsilon, point.y(), point.z());
        vec3 offsetZ = vec3(point.x(), point.y(), point.z() + epsilon);
        vec2 heights = vec2(waveHeight(waveTime, offsetX, 0.0f, 0, ITER_FRAGMENT),
                waveHeight(waveTime, offsetZ, 0.0f, 0, ITER_FRAGMENT));
        return normalFromHeights(point.y(), epsilon, centerResidual, heights);
    }

    @Reflect
    static vec3 normalFromHeights(float y, float epsilon, float centerResidual, vec2 heights) {
        float xResidual = y - heights.x();
        float zResidual = y - heights.y();
        return normalize(vec3(xResidual - centerResidual, epsilon, zResidual - centerResidual));
    }

    @Reflect
    static vec2 offsetWaveHeights(float waveTime, vec3 point, float epsilon) {
        // Keep the probe coordinates scalar to avoid temporary vectors when
        // HotSpot cannot inline every octave call in this loop.
        float xProbeU = (point.x() + epsilon) * 0.75f;
        float xProbeV = point.z();
        float zProbeU = point.x() * 0.75f;
        float zProbeV = point.z() + epsilon;
        float heightX = 0.0f;
        float heightZ = 0.0f;
        float frequency = SEA_FREQ;
        float amplitude = SEA_HEIGHT;
        float choppy = SEA_CHOPPY;
        for (int i = 0; i < ITER_FRAGMENT; i++) {
            float waveX = waveOctave((xProbeU + waveTime) * frequency,
                    (xProbeV + waveTime) * frequency, choppy, true);
            waveX += waveOctave((xProbeU - waveTime) * frequency,
                    (xProbeV - waveTime) * frequency, choppy, true);
            heightX += waveX * amplitude;

            float waveZ = waveOctave((zProbeU + waveTime) * frequency,
                    (zProbeV + waveTime) * frequency, choppy, true);
            waveZ += waveOctave((zProbeU - waveTime) * frequency,
                    (zProbeV - waveTime) * frequency, choppy, true);
            heightZ += waveZ * amplitude;

            // Apply the same octave transform in the same FP32 order as waveHeight.
            float nextXProbeU = xProbeU * 1.6f + xProbeV * 1.2f;
            xProbeV = xProbeU * -1.2f + xProbeV * 1.6f;
            xProbeU = nextXProbeU;
            float nextZProbeU = zProbeU * 1.6f + zProbeV * 1.2f;
            zProbeV = zProbeU * -1.2f + zProbeV * 1.6f;
            zProbeU = nextZProbeU;
            frequency *= 1.9f;
            amplitude *= 0.22f;
            choppy = mix(choppy, 1.0f, 0.2f);
        }
        return vec2(heightX, heightZ);
    }

    @Reflect
    public static vec3 heightMapTracingVec3(float ftime, vec3 ori, vec3 dir, vec3 p) {
        vec4 surface = traceSurface(SEA_TIME(ftime), ori, dir, map(ftime, ori));
        return vec3(surface.x(), surface.y(), surface.z());
    }

    @Reflect
    static vec4 traceSurface(float waveTime, vec3 origin, vec3 direction, float originResidual) {
        // Return the ray point in xyz and its coarse wave height in w.
        float tm = 0.0f;
        float tx = 1000.0f;
        vec3 p = add(origin, mul(direction, tx));
        float height = waveHeight(waveTime, p, 0.0f, 0, ITER_GEOMETRY);
        float hx = p.y() - height;
        if (hx > 0.0f) {
            return vec4.vec4(p, height);
        }
        float hm = originResidual;
        for (int i = 0; i < NUM_STEPS; i++) {
            float tmid = mix(tm, tx, hm / (hm - hx));
            p = add(origin, mul(direction, tmid));
            height = waveHeight(waveTime, p, 0.0f, 0, ITER_GEOMETRY);
            float hmid = p.y() - height;
            if (abs(hmid) < EPSILON) {
                return vec4.vec4(p, height);
            }
            if (hmid < 0.0f) {
                tx = tmid;
                hx = hmid;
            } else {
                tm = tmid;
                hm = hmid;
            }
        }
        return vec4.vec4(p, height);
    }


    @Reflect
    static mat3 cameraRotation(float time) {
        vec3 angles = vec3(stableSinCos(time * 3.0f).x() * 0.1f,
                stableSinCos(time).x() * 0.2f + 0.3f, time);
        return fromEuler(angles);
    }

    @Reflect
    public static vec3 getPixel(vec2 fres, float ftime, vec2 coord, float time) {
        vec3 origin = vec3(0.0f, 3.5f, time * 5.0f);
        return samplePixel(fres, ftime, coord, origin, cameraRotation(time), map(ftime, origin));
    }

    @Reflect
    static vec3 samplePixel(vec2 fres, float ftime, vec2 coord, vec3 origin, mat3 rotation, float originResidual) {

        vec2 uv = div(coord, fres);
        uv = sub(mul(uv, 2.0f), 1.0f);
        uv = mul(uv, fres.x() / fres.y());

        vec3 dir = normalize(vec3(uv.x(), uv.y(), -2.0f));
        dir = add(dir, vec3(0f, 0f, length(uv) * 0.14f));
        dir = mul(normalize(dir), rotation);
        if (dir.y() >= 0.0f) {
            // These rays have zero water weight in the final blend.
            return getSkyColor(dir);
        }

        float waveTime = SEA_TIME(ftime);
        vec4 surface = traceSurface(waveTime, origin, dir, originResidual);
        vec3 p = vec3(surface.x(), surface.y(), surface.z());
        // Finish the center height from the exact sum left by the ray trace.
        float center = waveHeight(waveTime, p, surface.w(), ITER_GEOMETRY, ITER_FRAGMENT);
        vec3 dist = sub(p, origin);
        float epsilon = dot(dist, dist) * (0.1f / fres.x());
        vec3 n = normalFromHeights(p.y(), epsilon, p.y() - center, offsetWaveHeights(waveTime, p, epsilon));
        vec3 light = normalize(vec3(0.0f, 1.0f, 0.8f));

        // color
        return mix(
                getSkyColor(dir),
                getSeaColor(p, n, light, dir, dist),
                pow(smoothstep(0.0f, -0.02f, dir.y()), 0.2f));
    }


    @Reflect public static vec4 createPixel(vec2 fres, float ftime, vec2 fmouse, vec2 fragCoord){
        float time = ftime * 0.3f + fmouse.x() * 0.01f;
        // All nine rays share the camera and the surface residual at their origin.
        vec3 origin = vec3(0.0f, 3.5f, time * 5.0f);
        mat3 rotation = cameraRotation(time);
        float originResidual = map(ftime, origin);

        vec3 color = vec3(0f);
        for (int i = -1; i <= 1; i++) {
            for (int j = -1; j <= 1; j++) {
                vec2 uv = add(fragCoord, div(vec2(i, j), 3.0f));
                var pix = samplePixel(fres, ftime, uv, origin, rotation, originResidual);
                color = add(color, pix);
            }
        }
        color = div(color, 9.0f);
        // The water attenuation term can make a channel negative before gamma correction.
        return vec4.vec4(vec3.pow(vec3.max(color, 0.0f), vec3(0.65f)), 1.0f);
    }

    //https://www.shadertoy.com/view/Ms2SD1
    @Reflect public static vec4 mainImage(Uniforms uniforms, vec4 fragColor, vec2 fragCoord) {
        return createPixel(vec2(uniforms.iResolution().x(),uniforms.iResolution().y()),uniforms.iTime(),vec2(uniforms.iMouse().x(),uniforms.iMouse().y()),fragCoord);
    }

    @Reflect
    public static void penumbra( @MappableIface.RO Uniforms uniforms, @MappableIface.RW F32Array f32Array) {
        int width = (int) uniforms.iResolution().x();
        int height = (int) uniforms.iResolution().y();
        var fragColor = mainImage(uniforms, vec4.vec4(0f), vec2.vec2((float)(GIX() % width), (float)(height-(GIX() / width))));
        f32Array.array(GIX() * 3, fragColor.x());
        f32Array.array(GIX() * 3+1, fragColor.y());
        f32Array.array(GIX() * 3+2, fragColor.z());
    }

    @Reflect
    static public void compute(final ComputeContext computeContext, @MappableIface.RO Uniforms uniforms, @MappableIface.RO F32Array image, int width, int height) {
        computeContext.dispatchKernel(NDRange.of1D(width * height), () -> penumbra( uniforms, image));
    }

    public static void update(  Accelerator acc, Uniforms uniforms, F32Array f32Array, int width, int height) {
        acc.compute((@Reflect Compute) cc -> compute(cc, uniforms, f32Array, width, height));
    }

    static void main(String[] args) {
        var acc = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        var shader = ShaderViewer.of(acc, SeaScapeShader.class,512, 512);
        shader.startLoop((uniforms, f32Array) -> update( acc, uniforms, f32Array, shader.view.getWidth(), shader.view.getHeight()));
    }
}
