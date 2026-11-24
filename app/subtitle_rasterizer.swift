import CoreGraphics
import CoreText
import Foundation
import ImageIO
import UniformTypeIdentifiers

struct RenderedWord: Codable {
    let text: String
    let active: Bool
}

struct OverlaySpec: Codable {
    let filename: String
    let lines: [[RenderedWord]]
}

func textLineWidth(_ words: [RenderedWord], font: CTFont, spacing: CGFloat) -> CGFloat {
    var width: CGFloat = 0
    for (index, word) in words.enumerated() {
        let attributed = NSAttributedString(string: word.text, attributes: [kCTFontAttributeName as NSAttributedString.Key: font])
        let line = CTLineCreateWithAttributedString(attributed)
        width += CGFloat(CTLineGetTypographicBounds(line, nil, nil, nil))
        if index > 0 { width += spacing }
    }
    return width
}

func drawWord(
    _ word: RenderedWord,
    context: CGContext,
    font: CTFont,
    x: CGFloat,
    y: CGFloat,
    shadowColor: CGColor,
    textColor: CGColor
) -> CGFloat {
    let attributes: [NSAttributedString.Key: Any] = [
        kCTFontAttributeName as NSAttributedString.Key: font,
        kCTForegroundColorAttributeName as NSAttributedString.Key: textColor,
    ]
    let line = CTLineCreateWithAttributedString(NSAttributedString(string: word.text, attributes: attributes))
    context.textPosition = CGPoint(x: x + 3, y: y - 3)
    CTLineDraw(
        CTLineCreateWithAttributedString(NSAttributedString(string: word.text, attributes: [
            kCTFontAttributeName as NSAttributedString.Key: font,
            kCTForegroundColorAttributeName as NSAttributedString.Key: shadowColor,
        ])),
        context
    )
    context.textPosition = CGPoint(x: x, y: y)
    CTLineDraw(line, context)
    return CGFloat(CTLineGetTypographicBounds(line, nil, nil, nil))
}

func render(_ spec: OverlaySpec, outputDirectory: URL) throws {
    let width = 1080
    let height = 1920
    let colorSpace = CGColorSpaceCreateDeviceRGB()
    guard let context = CGContext(
        data: nil,
        width: width,
        height: height,
        bitsPerComponent: 8,
        bytesPerRow: width * 4,
        space: colorSpace,
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    ) else { throw NSError(domain: "SubtitleRasterizer", code: 1) }

    context.clear(CGRect(x: 0, y: 0, width: width, height: height))
    let font = CTFontCreateWithName("Arial-Bold" as CFString, 62, nil)
    let spacing: CGFloat = 18
    let lineHeight: CGFloat = 78
    let totalHeight = CGFloat(spec.lines.count) * lineHeight
    let firstBaseline = CGFloat(height) * 0.34 + totalHeight / 2 - lineHeight
    let shadow = CGColor(red: 0, green: 0, blue: 0, alpha: 0.95)
    let white = CGColor(red: 1, green: 1, blue: 1, alpha: 1)
    let yellow = CGColor(red: 1, green: 0.82, blue: 0.05, alpha: 1)

    var lineWidths: [CGFloat] = []
    for line in spec.lines {
        lineWidths.append(textLineWidth(line, font: font, spacing: spacing))
    }
    let maxWidth = (lineWidths.max() ?? 0) + 52
    let boxRect = CGRect(x: (CGFloat(width) - maxWidth) / 2, y: firstBaseline - 34, width: maxWidth, height: totalHeight + 48)
    context.setFillColor(CGColor(red: 0, green: 0, blue: 0, alpha: 0.58))
    context.addPath(CGPath(roundedRect: boxRect, cornerWidth: 22, cornerHeight: 22, transform: nil))
    context.fillPath()

    for (lineIndex, line) in spec.lines.enumerated() {
        var x = (CGFloat(width) - lineWidths[lineIndex]) / 2
        let baseline = firstBaseline - CGFloat(lineIndex) * lineHeight
        for word in line {
            let color = word.active ? yellow : white
            let wordWidth = drawWord(word, context: context, font: font, x: x, y: baseline, shadowColor: shadow, textColor: color)
            x += wordWidth + spacing
        }
    }

    guard let image = context.makeImage() else { throw NSError(domain: "SubtitleRasterizer", code: 2) }
    let outputURL = outputDirectory.appendingPathComponent(spec.filename)
    guard let destination = CGImageDestinationCreateWithURL(outputURL as CFURL, UTType.png.identifier as CFString, 1, nil) else {
        throw NSError(domain: "SubtitleRasterizer", code: 3)
    }
    CGImageDestinationAddImage(destination, image, nil)
    if !CGImageDestinationFinalize(destination) { throw NSError(domain: "SubtitleRasterizer", code: 4) }
}

let arguments = CommandLine.arguments
guard arguments.count == 3 else { throw NSError(domain: "SubtitleRasterizer", code: 5) }
let inputURL = URL(fileURLWithPath: arguments[1])
let outputURL = URL(fileURLWithPath: arguments[2], isDirectory: true)
let specs = try JSONDecoder().decode([OverlaySpec].self, from: Data(contentsOf: inputURL))
try FileManager.default.createDirectory(at: outputURL, withIntermediateDirectories: true)
for spec in specs { try render(spec, outputDirectory: outputURL) }
